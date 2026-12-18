import asyncio
import threading
import hashlib
import inspect
import logging
import os
import re
import time
import builtins
import tomllib
from collections import UserDict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from textual.containers import VerticalScroll
from textual.css.query import QueryError
from textual.errors import NoWidget
from textual.events import Key
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    Input,
    OptionList,
    Select,
    SelectionList,
    Static,
    TextArea,
)

from Tests.private_profile import is_private_profile_child, private_profile_test
from Tests.UI.app_factory import set_runtime_source_state
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
    _static_text,
    _visible_text,
    _wait_for_selector,
)
from Tests.UI.theme_editor_helpers import open_theme_editor
from Tests.UI.test_console_session_settings import (
    _assert_public_value_equal,
    _assert_schema_key_absent,
    _bare_console_state_screen,
)
import tldw_chatbook.UI.Screens.settings_screen as settings_screen_module
import tldw_chatbook.UI.Screens.settings_endpoint_probe as settings_endpoint_probe_module
import tldw_chatbook.config as config_module
from tldw_chatbook.Chat import provider_setup_persistence as provider_persistence_module
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_context_policy import ConsoleContextPolicyOverrides
from tldw_chatbook.Chat.console_provider_support import MODEL_CONFIG_FIELDS
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.provider_catalog import PROVIDER_DISPLAY_NAMES
from tldw_chatbook.Constants import TAB_CHAT
from tldw_chatbook.config import ConfigMutationResult
from tldw_chatbook.Chat import provider_readiness as provider_readiness_module
from tldw_chatbook.LLM_Provider_Catalog.provider_model_resolution import (
    resolve_effective_provider_model,
)
from tldw_chatbook.UI.Screens.settings_screen import (
    MODEL_DISCOVERY_IDLE_COPY,
    SettingsScreen,
)
from tldw_chatbook.UI.Navigation.conversation_settings_navigation import (
    ConsoleSettingsReturnTarget,
    ConversationSettingsReturnIntent,
    ConversationSettingsReturnOutcome,
    ProviderSettingsNavigationTarget,
)
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Navigation.pending_handoff_store import (
    HandoffChannel,
    PendingHandoffStore,
)
from tldw_chatbook.UI.Settings_Modules.settings_config_adapter import (
    SettingsConfigAdapter,
    failure_status_text,
    redact_secret_text,
)
from tldw_chatbook.state.settings_config_models import (
    SettingsCategoryId,
    SettingsDraft,
    SettingsValidationResult,
)
from tldw_chatbook.Widgets.Console.console_settings_modal import (
    ConsoleSettingsDraftSnapshot,
)
from tldw_chatbook.UI.Screens.settings_endpoint_probe import (
    SettingsEndpointProbeOutcome,
    SettingsEndpointProbePurpose,
    probe_settings_endpoint,
)
from tldw_chatbook.ACP_Interop.runtime_session import ACPRuntimeSessionState
from tldw_chatbook.Chat.console_chat_models import ConsoleWorkspaceContext
from tldw_chatbook.Chat.console_exchange_capture import CaptureDetail
from tldw_chatbook.Chat.console_chat_controller import (
    CapturePolicyMutationResult,
    CapturePolicyMutationStatus,
)
from tldw_chatbook.Chat.console_exchange_capture import (
    CapturePolicyResolution,
    CapturePolicySource,
)
from tldw_chatbook.Home.dashboard_state import (
    HomeDashboardInput,
    summarize_home_dashboard,
)
from tldw_chatbook.Sync_Interop.sync_promotion_state import SyncPromotionState
from tldw_chatbook.Sync_Interop.manual_sync_control import (
    ManualSyncPreview,
    ManualSyncRunResult,
)
from tldw_chatbook.Sync_Interop.conflict_review import SyncV2ConflictReviewItem
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.Workspaces.display_state import LIBRARY_WORKSPACE_VISIBILITY_COPY
from tldw_chatbook.Workspaces.models import (
    WorkspaceAuthority,
    WorkspaceRecord,
    WorkspaceSyncStatus,
)
from tldw_chatbook.runtime_policy.types import RuntimeSourceState
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
    DiscoveredModel,
    ModelDiscoveryError,
    ModelDiscoveryResult,
    PersistenceResult,
)

DUMMY_REDACTION_ENV_VALUE = "redaction-fixture-env-value"
DUMMY_REDACTION_CONFIG_VALUE = "redaction-fixture-config-value"
DUMMY_REDACTION_SERVER_VALUE = "redaction-fixture-server-value"
_BACKUP_LOAD_EVENT_WAIT_SECONDS = 5.0
_BACKUP_LOAD_WORKER_RELEASE_TIMEOUT_SECONDS = 10.0

PERSISTED_PROVIDER_ALIASES = (
    ("llama.cpp", "llama_cpp"),
    ("Hugging Face", "huggingface"),
    ("Custom OpenAI", "custom"),
    ("custom-openai-api", "custom"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mutation_result", "expected_status"),
    [
        (
            ConfigMutationResult(False, False, None, True, "identity_changed"),
            "Failed — settings changed; reload and try again",
        ),
        (
            ConfigMutationResult(False, False, "before_replace"),
            "Failed — Safe state is active for this session; file save failed",
        ),
        (
            ConfigMutationResult(True, False, "cache_reload"),
            "Saved and active — settings cache refresh degraded",
        ),
    ],
)
@private_profile_test
async def test_console_capture_settings_reports_structured_mutation_outcomes(
    request, monkeypatch, mutation_result, expected_status
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR)
        await pilot.pause()
        screen.query_one(
            "#settings-console-exchange-capture-enabled", Checkbox
        ).value = True
        screen.query_one(
            "#settings-console-exchange-capture-detail", Select
        ).value = CaptureDetail.SAFE.value
        monkeypatch.setattr(
            settings_screen_module,
            "apply_console_capture_settings",
            lambda **_kwargs: mutation_result,
        )
        monkeypatch.setattr(
            settings_screen_module,
            "runtime_capture_policy",
            lambda: SimpleNamespace(
                enabled=True, detail=CaptureDetail.SAFE, generation=8
            ),
        )
        button = screen.query_one("#settings-console-exchange-capture-apply", Button)
        screen.handle_console_exchange_capture_apply(
            SimpleNamespace(stop=lambda: None, button=button)
        )
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert screen._console_capture_status == expected_status


@pytest.mark.asyncio
@private_profile_test
async def test_console_trace_viewer_full_uses_explicit_confirmation(
    request, monkeypatch
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR)
        await pilot.pause()
        screen.query_one(
            "#settings-console-exchange-capture-enabled", Checkbox
        ).value = True
        screen.query_one(
            "#settings-console-exchange-capture-detail", Select
        ).value = CaptureDetail.SAFE.value
        screen.query_one(
            "#settings-console-trace-viewer-profile", Select
        ).value = "full"
        confirmation = AsyncMock(return_value=True)
        monkeypatch.setattr(host, "push_screen_wait", confirmation)
        calls: list[dict[str, object]] = []

        def apply(**kwargs):
            calls.append(kwargs)
            return ConfigMutationResult(True, True, None)

        monkeypatch.setattr(
            settings_screen_module, "apply_console_capture_settings", apply
        )
        monkeypatch.setattr(
            settings_screen_module,
            "runtime_capture_policy",
            lambda: SimpleNamespace(
                enabled=True,
                detail=CaptureDetail.SAFE,
                generation=8,
                pii_redaction_enabled=False,
                viewer_profile="safe",
            ),
        )
        button = screen.query_one("#settings-console-exchange-capture-apply", Button)
        screen.handle_console_exchange_capture_apply(
            SimpleNamespace(stop=lambda: None, button=button)
        )
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        modal = confirmation.await_args.args[0]
        assert "PII detectors missed" in modal.message
        assert calls and calls[0]["detail"] is CaptureDetail.SAFE
        assert calls[0]["viewer_profile"] == "full"


@pytest.mark.asyncio
@private_profile_test
async def test_console_capture_settings_ignores_retired_detail_for_disclosure(
    request,
    monkeypatch,
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR)
        await pilot.pause()
        snapshot = SimpleNamespace(
            enabled=False,
            next_detail=CaptureDetail.FULL,
            conversation_detail=None,
            global_detail=CaptureDetail.SAFE,
            config_generation=8,
            policy_revision=11,
        )
        applied_snapshot = SimpleNamespace(
            **snapshot.__dict__,
            effective=CapturePolicyResolution(
                True, CaptureDetail.FULL, CapturePolicySource.NEXT_SEND, ()
            ),
        )
        coordinator = Mock(
            return_value=CapturePolicyMutationResult(
                CapturePolicyMutationStatus.APPLIED,
                applied_snapshot,
                False,
                None,
            )
        )
        controller = SimpleNamespace(
            store=SimpleNamespace(active_session_id="session-a"),
            capture_policy_snapshot=lambda _session: snapshot,
            apply_global_capture_settings_async=AsyncMock(side_effect=coordinator),
        )
        app.console_runtime = SimpleNamespace(chat_controller=controller)
        screen._console_capture_policy = SimpleNamespace(
            enabled=False, detail=CaptureDetail.SAFE, generation=8
        )
        screen.query_one(
            "#settings-console-exchange-capture-enabled", Checkbox
        ).value = True
        screen.query_one(
            "#settings-console-exchange-capture-detail", Select
        ).value = CaptureDetail.SAFE.value
        confirmation = AsyncMock(return_value=True)
        monkeypatch.setattr(host, "push_screen_wait", confirmation)
        monkeypatch.setattr(
            settings_screen_module,
            "runtime_capture_policy",
            lambda: SimpleNamespace(
                enabled=True, detail=CaptureDetail.SAFE, generation=9
            ),
        )
        button = screen.query_one("#settings-console-exchange-capture-apply", Button)

        screen.handle_console_exchange_capture_apply(
            SimpleNamespace(stop=lambda: None, button=button)
        )
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        confirmation.assert_not_awaited()
        coordinator.assert_called_once_with(
            enabled=True,
            detail=CaptureDetail.SAFE,
            expected_config_generation=8,
            expected_policy_revision=11,
            pii_redaction_enabled=False,
            viewer_profile="safe",
        )


def _assert_private_values_absent(
    surface: object,
    private_values: tuple[str, ...],
    *,
    surface_label: str,
) -> None:
    """Fail without echoing a private value or inspected surface."""
    rendered = surface if isinstance(surface, str) else repr(surface)
    if any(value in rendered for value in private_values):
        pytest.fail(
            f"private value leaked through {surface_label}",
            pytrace=False,
        )


def _assert_private_value_matches_opaquely(
    actual: object,
    expected: str,
    *,
    surface_label: str,
) -> None:
    """Compare private text by one-way digest and keep failures value-free."""
    if not isinstance(actual, str):
        pytest.fail(
            f"private value missing from {surface_label}",
            pytrace=False,
        )
    actual_digest = hashlib.sha256(actual.encode("utf-8")).digest()
    expected_digest = hashlib.sha256(expected.encode("utf-8")).digest()
    if actual_digest != expected_digest:
        pytest.fail(
            f"private value mismatch in {surface_label}",
            pytrace=False,
        )


def _assert_log_capture_is_live_and_private_free(
    *,
    saw_safe_marker: bool,
    saw_private_value: bool,
    surface_label: str,
) -> None:
    """Assert a logger capture without retaining or rendering its messages."""
    if not saw_safe_marker:
        pytest.fail(f"safe marker missing from {surface_label}", pytrace=False)
    if saw_private_value:
        pytest.fail(f"private value leaked through {surface_label}", pytrace=False)


def _assert_public_text_present(
    surface: str,
    expected_text: str,
    *,
    surface_label: str,
) -> None:
    """Check a public marker without rendering the inspected surface on failure."""
    if expected_text not in surface:
        pytest.fail(f"public marker missing from {surface_label}", pytrace=False)


def _capture_provider_settings_mutations(monkeypatch):
    calls = []

    # TASK-35011: the real writer also takes the locked-snapshot check an s
    # that adds a discovered pick passes; this fake applies regardless.
    def apply_mutation(section_values, *, delete_keys=None, **_preconditions):
        calls.append((section_values, delete_keys or {}))
        return ConfigMutationResult(True, True, None)

    monkeypatch.setattr(
        provider_persistence_module,
        "apply_settings_mutation_to_cli_config",
        apply_mutation,
    )
    return calls


class StyledSettingsDestinationHarness(DestinationHarness):
    CSS_PATH = str(
        Path(__file__).parents[2] / "tldw_chatbook/css/tldw_cli_modular.tcss"
    )


class ConversationReturnSettingsHarness(DestinationHarness):
    def __init__(self, app_instance):
        super().__init__(app_instance, "settings")
        self.navigation_messages: list[NavigateToScreen] = []

    def on_navigate_to_screen(self, message: NavigateToScreen) -> None:
        self.navigation_messages.append(message)
        message.stop()


async def _settle_settings_mount_storm(pilot) -> None:
    """Deterministically wait out the Settings mount-time refresh.

    Mounting Settings queues the combined ``_refresh_sync_rows`` thread
    worker (task-290 coalesced the former two-worker storm); its completion
    applies both row sets in one hop, triggering ONE ``recompose=True``
    rebuild at a nondeterministic moment shortly after mount. Waiting for
    worker completion plus a pause makes every later query/click land on
    the settled DOM.
    """
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()


async def _reveal_settings_category_button(screen, pilot, selector: str) -> None:
    """Expand the Domain Defaults rail group when the target button is collapsed away."""
    try:
        button = screen.query_one(selector)
    except QueryError:
        return
    if button.display:
        return
    toggles = screen.query("#settings-category-group-domain-defaults")
    if toggles:
        # press() instead of pilot.click: hit-testing is unreliable in the
        # unstyled harness near the viewport edge.
        toggles.first().press()
        await pilot.pause()


async def _open_settings_category(pilot, selector: str) -> None:
    """Click a Settings category rail button with the mount storm settled."""
    await _settle_settings_mount_storm(pilot)
    await _reveal_settings_category_button(pilot.app.screen, pilot, selector)
    try:
        button = pilot.app.screen.query_one(selector)
        category_list = pilot.app.screen.query_one("#settings-category-list")
        category_list.scroll_to_widget(button, animate=False)
        await pilot.pause()
    except QueryError:
        pass
    await pilot.click(selector)
    await pilot.pause()


def test_settings_category_ids_include_theme_and_splash():
    assert SettingsCategoryId.THEME.value == "theme"
    assert SettingsCategoryId.SPLASH_SCREEN.value == "splash_screen"


@pytest.mark.asyncio
@private_profile_test
def test_theme_and_splash_appear_in_settings_sidebar(request):
    screen = SettingsScreen(_build_test_app())
    summaries = screen._category_summaries()
    values = {s.category.value for s in summaries}
    assert "theme" in values
    assert "splash_screen" in values


def test_self_contained_editor_categories_not_in_guided_mutation():
    assert (
        SettingsCategoryId.THEME
        not in settings_screen_module.GUIDED_SETTINGS_MUTATION_CATEGORIES
    )
    assert (
        SettingsCategoryId.SPLASH_SCREEN
        not in settings_screen_module.GUIDED_SETTINGS_MUTATION_CATEGORIES
    )
    # Internal Prompts is a third self-contained editor (mirrors Theme): it owns
    # its own persistence via the InternalPromptsPanel Save/Reset buttons and
    # must never be added to the guided-mutation set.
    assert (
        SettingsCategoryId.INTERNAL_PROMPTS
        not in settings_screen_module.GUIDED_SETTINGS_MUTATION_CATEGORIES
    )


@pytest.mark.bootstrap_profile
def test_internal_prompts_appears_in_settings_sidebar_expert_group():
    screen = SettingsScreen(_build_test_app())
    summaries = screen._category_summaries()
    values = {s.category.value for s in summaries}
    assert "internal-prompts" in values

    groups = dict(screen._category_groups())
    assert SettingsCategoryId.INTERNAL_PROMPTS in groups["Expert"]
    assert SettingsCategoryId.ADVANCED_CONFIG in groups["Expert"]


@pytest.mark.bootstrap_profile
def test_settings_category_summaries_cover_every_category_id_exactly_once():
    """Guards the total sidebar category count.

    Adding Internal Prompts brought the total from 19 to 20; adding Image Gen
    (Settings > Image Gen task 4) brought it to 21; adding Workspaces
    (settings-workspaces-folder-roots task 8) brought it to 22; Speech & TTS
    (TASK-1984) brought it to 23; About (TASK-2775) brought it to 24; Video
    Gen (video-generation-foundation) brought it to 25; Agents
    (supervisor-fleet PR-1 task 6) brought it to 26; Web Search (TASK-32189)
    brought it to 27; the Dreams and Guardian surfaces brought the current
    total from 31 to 33. This pins the literal
    count so the next addition must touch this assertion deliberately, and
    cross-checks that summaries neither miss nor duplicate an enum member.
    """
    screen = SettingsScreen(_build_test_app())
    summaries = screen._category_summaries()
    assert {
        summary.category: (summary.title, summary.status)
        for summary in summaries
        if summary.category in {SettingsCategoryId.DREAMS, SettingsCategoryId.GUARDIAN}
    } == {
        SettingsCategoryId.DREAMS: ("Dreams", "Immediate actions"),
        SettingsCategoryId.GUARDIAN: ("Guardian", "Immediate actions"),
    }
    assert {SettingsCategoryId.DREAMS, SettingsCategoryId.GUARDIAN} <= set(
        dict(screen._category_groups())["Domain Defaults"]
    )
    assert len(summaries) == len(list(SettingsCategoryId)) == 33
    assert {s.category for s in summaries} == set(SettingsCategoryId)


@pytest.mark.bootstrap_profile
def test_settings_category_groups_cover_every_category_id_exactly_once():
    """Guards against a category losing its sidebar group placement.

    A category can have a summary (so the count test above stays green) yet be
    absent from every group tuple in `_category_groups()` -- the sidebar is built
    by walking the groups, not the summaries, so that category renders no
    sidebar button at all. This is exactly how VIDEO_GENERATION shipped
    unreachable on dev: it had a summary but no group tuple entry. Assert every
    SettingsCategoryId appears in exactly one group tuple.
    """
    screen = SettingsScreen(_build_test_app())
    groups = screen._category_groups()
    flattened = [
        category for _group_title, category_ids in groups for category in category_ids
    ]
    # No duplicates -- each id lives in exactly one group tuple.
    assert len(flattened) == len(set(flattened))
    # Full coverage -- no id is missing from every group tuple.
    assert set(flattened) == set(SettingsCategoryId)


@pytest.mark.bootstrap_profile
def test_inspector_guidance_covers_every_settings_category():
    """Every non-domain sidebar category must have an explicit guidance entry.

    Regression: THEME and SPLASH_SCREEN were added to the sidebar without
    guidance entries, so selecting them raised KeyError inside compose and
    crashed the whole app. The runtime now returns a generic fallback so a
    missing entry can never crash, which means asserting a truthy return would
    always pass. This test guards the stronger property instead -- that every
    category outside DOMAIN_SETTINGS_CATEGORY_IDS is an explicit key in
    _INSPECTOR_GUIDANCE -- so a new category without real guidance fails CI
    rather than silently shipping the generic fallback to users.
    """
    screen = SettingsScreen(_build_test_app())
    for category in SettingsCategoryId:
        guidance = screen._inspector_guidance(category)
        assert guidance, f"no inspector guidance for {category!r}"
        if category in settings_screen_module.DOMAIN_SETTINGS_CATEGORY_IDS:
            continue
        assert category in settings_screen_module._INSPECTOR_GUIDANCE, (
            f"{category!r} has no explicit guidance entry and would fall back "
            f"to generic text; add it to _INSPECTOR_GUIDANCE"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_theme_category_opens_without_crashing(request):
    """Selecting the Theme category mounts its picker without crashing compose.

    The pane mounting is the regression signal: the original bug raised
    KeyError inside compose, so a crash would leave it unmounted and time this
    wait out. TASK-32948 (spec D1): Theme opens on the picker, the editor sits
    behind Clone/New. Editor content is verified in test_settings_theme_editor.py.
    """
    app = _build_test_app()
    host = ConversationReturnSettingsHarness(app)
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-theme")
        screen = _active_destination_screen(host)
        # Poll rather than a fixed settle: selecting a category triggers a
        # recompose whose mount lands at a load-dependent moment.
        await _wait_for_selector(screen, pilot, "#settings-theme-picker", timeout=8.0)
        assert (
            screen.query_one("#settings-theme-pane").current == "settings-theme-picker"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_splash_screen_category_opens_without_crashing(request):
    """Selecting the Splash Screen category mounts its viewer without crashing compose."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-splash_screen")
        screen = _active_destination_screen(host)
        await _wait_for_selector(
            screen, pilot, "#settings-splash-screen-viewer", timeout=8.0
        )


class FakeSettingsModelDiscoveryScope:
    def __init__(
        self,
        *,
        result: ModelDiscoveryResult,
        persistence_result: PersistenceResult | None = None,
    ) -> None:
        self.result = result
        self.persistence_result = persistence_result or PersistenceResult(
            provider=result.provider,
            provider_list_key=result.provider_list_key,
            status="saved",
            saved_model_ids=(),
            message="No new discovered models to save.",
        )
        self.discover_calls = []
        self.persist_calls = []
        self.clear_calls = []

    async def discover_models(self, **kwargs):
        self.discover_calls.append(kwargs)
        return self.result

    async def persist_discovered_models_to_settings(self, **kwargs):
        self.persist_calls.append(kwargs)
        return self.persistence_result

    async def clear_discovered_models(self, **kwargs):
        self.clear_calls.append(kwargs)


def _discovered_model(model_id: str, *, provider: str = "openai") -> DiscoveredModel:
    return DiscoveredModel(
        provider=provider,
        provider_list_key=provider,
        model_id=model_id,
        display_name=model_id,
        source="runtime_discovered",
        endpoint_fingerprint="fp-test",
        discovered_at="2026-06-04T00:00:00Z",
        metadata_raw_safe={"owned_by": "test-provider"},
    )


def _app(
    *,
    provider=None,
    api_model=None,
    model=None,
    defaults=None,
):
    return SimpleNamespace(
        app_config={"chat_defaults": defaults or {}},
        chat_api_provider_value=provider,
        chat_api_model_value=api_model,
        chat_model_value=model,
    )


def _provider_test_rows_of(result: str) -> list[tuple[str, str]]:
    """TASK-33002.2: the Test result as (label, text) rows, in display order."""
    rows = []
    for line in str(result).splitlines():
        label, _gap, text = line.partition("  ")
        rows.append((label, text.strip()))
    return rows


def _private_config_path() -> Path:
    """Verify the profile path before inspecting or writing the test config."""
    path = Path(config_module.get_cli_config_path())
    assert path.resolve() == Path(os.environ["TLDW_CONFIG_PATH"]).resolve()
    return path


async def _wait_for_settings_text(
    screen,
    pilot,
    expected_text: str,
    *,
    timeout: float = 5.0,  # noqa: ASYNC109 - shared polling helper with keyword callers
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if expected_text in _visible_text(screen):
            await pilot.pause()
            return
        await pilot.pause(0.01)
    raise AssertionError(
        f"Timed out waiting for {expected_text!r}. Visible text: {_visible_text(screen)}"
    )


async def _select_settings_category(
    screen,
    pilot,
    category: SettingsCategoryId | str,
    *,
    expected_text: str | None = None,
    selector: str | None = None,
    wait_seconds: float = 4.0,
) -> None:
    category_value = (
        category.value if isinstance(category, SettingsCategoryId) else str(category)
    )
    button_selector = f"#settings-category-{category_value}"
    await _wait_for_selector(screen, pilot, button_selector, timeout=wait_seconds)
    await _reveal_settings_category_button(screen, pilot, button_selector)
    try:
        category_list = screen.query_one("#settings-category-list")
        category_list.scroll_to_widget(
            screen.query_one(button_selector), animate=False, immediate=True
        )
        await pilot.pause()
    except QueryError:
        pass
    await pilot.click(button_selector)

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        active = getattr(screen, "active_category", None) == category_value
        has_text = expected_text is None or expected_text in _visible_text(screen)
        has_selector = selector is None or bool(screen.query(selector))
        if active and has_text and has_selector:
            await pilot.pause()
            return
        await pilot.pause(0.01)
    raise AssertionError(
        f"Timed out waiting for Settings category {category_value!r}. "
        f"Visible text: {_visible_text(screen)}"
    )


async def _wait_for_settings_value(
    screen,
    pilot,
    selector: str,
    expected_value: str,
    widget_type: type[Input] | type[Select],
    *,
    wait_seconds: float = 4.0,
) -> None:
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if screen.query(selector):
            field = screen.query_one(selector, widget_type)
            if field.value == expected_value:
                await pilot.pause()
                return
        await pilot.pause(0.01)
    actual = (
        screen.query_one(selector, widget_type).value
        if screen.query(selector)
        else "<missing>"
    )
    raise AssertionError(
        f"Timed out waiting for {selector} value {expected_value!r}; actual={actual!r}"
    )


async def _open_enclosing_disclosures(pilot, widget) -> None:
    """Open any closed disclosure around a control, as a user does first.

    TASK-33007.6, changed on purpose: Providers & Models folds its rarely
    used controls into closed one-row Advanced disclosures, and a control
    inside a closed one has no region to click.

    Args:
        pilot: The running app's pilot.
        widget: The control about to be clicked.
    """
    closed = [
        node
        for node in widget.ancestors
        if isinstance(node, Collapsible) and node.collapsed
    ]
    for node in closed:
        node.collapsed = False
    if closed:
        await pilot.pause()


async def _click_scrolled_settings_button(screen, pilot, selector: str) -> Button:
    button = screen.query_one(selector, Button)
    await _open_enclosing_disclosures(pilot, button)
    detail_pane = screen.query_one("#settings-detail-pane-body", VerticalScroll)
    detail_pane.scroll_to_widget(
        button,
        animate=False,
        immediate=True,
        top=True,
        force=True,
    )
    await pilot.pause()
    await pilot.click(selector)
    return button


async def _click_scrolled_settings_checkbox(screen, pilot, selector: str) -> Checkbox:
    checkbox = screen.query_one(selector, Checkbox)
    await _open_enclosing_disclosures(pilot, checkbox)
    detail_pane = screen.query_one("#settings-detail-pane-body", VerticalScroll)
    detail_pane.scroll_to_widget(
        checkbox,
        animate=False,
        immediate=True,
        top=True,
        force=True,
    )
    await pilot.pause()
    await pilot.click(selector)
    return checkbox


async def _wait_for_settings_search_focus(
    screen, pilot, *, wait_seconds: float = 2.0
) -> None:
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        search = screen.query_one("#settings-category-search", Input)
        if search.has_focus:
            await pilot.pause()
            return
        await pilot.pause(0.01)
    raise AssertionError("Timed out waiting for Settings category search focus")


# TASK-1310: task-648 (d15882398, "own provider selection by lifetime") changed
# resolve_effective_provider_model's contract from an app-instance carrying
# reactive chat_api_provider_value/chat_api_model_value/chat_model_value
# attributes to a plain `persisted_defaults: Mapping` argument, and dropped the
# "ignore the default-OpenAI reactive value" special case entirely (nothing
# reactive is consulted any more). The tests below were never migrated off the
# old app-instance shape; they are updated here to the current contract rather
# than reintroducing the removed app-reactive coupling. See
# Tests/Provider/test_provider_model_resolution.py for the canonical coverage
# of the new contract, including test_explicit_api_has_no_application_parameter
# which guards against regressing back to an app_instance parameter.


def test_effective_provider_model_prefers_console_overrides():
    persisted_defaults = {"provider": "llama_cpp", "model": "qwen"}

    result = resolve_effective_provider_model(
        persisted_defaults,
        console_provider="Anthropic",
        console_model="claude",
    )

    assert result.provider == "Anthropic"
    assert result.model == "claude"
    assert result.provider_source == "console_session"
    assert result.model_source == "console_session"


def test_effective_provider_model_preserves_configured_provider_when_reactive_is_default_openai():
    """Preserve a non-OpenAI configured provider under the current fallback.

    Task-648 removed the app-reactive fallback; the persisted-defaults-only
    fallback must still preserve a non-OpenAI configured provider (no
    OpenAI-default special case exists to override it any more).
    """
    persisted_defaults = {"provider": "llama_cpp", "model": "qwen"}

    result = resolve_effective_provider_model(persisted_defaults)

    assert result.provider == "llama_cpp"
    assert result.provider_source == "chat_defaults"
    assert result.model == "qwen"


def test_effective_provider_model_prefers_settings_draft_values():
    persisted_defaults = {"provider": "llama_cpp", "model": "qwen"}

    result = resolve_effective_provider_model(
        persisted_defaults,
        settings_provider="Ollama",
        settings_model="llama3.1",
    )

    assert result.provider == "Ollama"
    assert result.model == "llama3.1"
    assert result.provider_source == "settings_draft"
    assert result.model_source == "settings_draft"


def test_effective_provider_model_ignores_blank_provider_overrides_for_default_fallback():
    persisted_defaults = {"provider": "llama_cpp", "model": "qwen"}

    result = resolve_effective_provider_model(
        persisted_defaults,
        settings_provider=" ",
        console_provider="None",
    )

    assert result.provider == "llama_cpp"
    assert result.provider_source == "chat_defaults"


def test_effective_provider_model_ignores_blank_reactive_provider_for_default_fallback():
    """Blank configured providers pass through as the chat_defaults fallback.

    Task-648 dropped the app-reactive provider signal entirely; the closest
    surviving edge case is a blank/placeholder *configured* provider value,
    which passes straight through (only the settings/console override paths
    run blank-text filtering).
    """
    for configured_provider in ("", " ", "None"):
        persisted_defaults = {"provider": configured_provider, "model": "qwen"}

        result = resolve_effective_provider_model(persisted_defaults)

        assert result.provider == configured_provider
        assert result.provider_source == "chat_defaults"


def test_effective_provider_model_ignores_textual_blank_select_provider_for_default_fallback():
    persisted_defaults = {"provider": "llama_cpp", "model": "qwen"}

    result = resolve_effective_provider_model(
        persisted_defaults, settings_provider=Select.BLANK
    )

    assert result.provider == "llama_cpp"
    assert result.provider_source == "chat_defaults"


def test_effective_provider_model_ignores_blank_model_overrides_for_default_fallback():
    persisted_defaults = {"provider": "llama_cpp", "model": "qwen"}

    for blank_model in ("", " ", "None", Select.BLANK):
        result = resolve_effective_provider_model(
            persisted_defaults,
            settings_model=blank_model,
            console_model=" ",
        )

        assert result.model == "qwen"
        assert result.model_source == "chat_defaults"


def test_effective_provider_model_handles_non_mapping_app_config():
    """resolve_effective_provider_model now requires persisted_defaults itself
    to be a Mapping (it no longer unwraps an app-instance's app_config), so a
    non-mapping argument raises instead of silently resolving to None values."""
    with pytest.raises(TypeError, match="mapping"):
        resolve_effective_provider_model([])


def test_settings_draft_tracks_dirty_values():
    draft = SettingsDraft(category=SettingsCategoryId.CONSOLE_BEHAVIOR)
    draft.set_value("collapse_large_pastes", True, False)

    assert draft.is_dirty
    assert draft.dirty_keys == {"collapse_large_pastes"}


def test_redact_secret_text_removes_api_key_like_values():
    text = "failed with OPENAI_API_KEY=sk-secret-token and token abc"

    redacted = redact_secret_text(text)

    assert "sk-secret-token" not in redacted
    assert "OPENAI_API_KEY=<redacted>" in redacted


@pytest.mark.parametrize(
    ("text", "secret", "expected_fragment"),
    [
        pytest.param(
            "rejected: Authorization: Bearer sk-live-abc123",
            "sk-live-abc123",
            "Bearer <redacted>",
            id="authorization-bearer-header",
        ),
        pytest.param(
            "X-Api-Key: sk-live-abc123 was rejected",
            "sk-live-abc123",
            "X-Api-Key: <redacted>",
            id="colon-separated-credential-header",
        ),
        pytest.param(
            "GET https://svc/customsearch/v1?key=AIzaSyLIVE0123456789&cx=017 failed",
            "AIzaSyLIVE0123456789",
            "?key=<redacted>&cx=017",
            id="bare-key-query-parameter",
        ),
        pytest.param(
            "POST https://svc/v1/models?api_key=sk-live-abc123 -> 401",
            "sk-live-abc123",
            "api_key=<redacted>",
            id="api-key-query-parameter",
        ),
    ],
)
def test_redact_secret_text_removes_header_and_query_string_secrets(
    text: str,
    secret: str,
    expected_fragment: str,
) -> None:
    """TASK-23190: the assignment rule alone missed both of these shapes.

    ``_SECRET_ASSIGNMENT_PATTERN`` classifies a value by the *name* to its
    left, so ``Authorization: Bearer <token>`` (the classifying name is
    ``Authorization``, which is not in the vocabulary) and ``?key=<token>``
    (``key`` alone is not either) were both displayed verbatim. Probed before
    the fix: both strings came back from ``redact_secret_text`` unchanged.
    """
    redacted = redact_secret_text(text)

    assert secret not in redacted
    assert expected_fragment in redacted


def test_redact_secret_text_leaves_secret_free_text_intact() -> None:
    """Negative control: an over-broad rule that redacts everything must fail.

    The bare-``key`` query rule is the risky one -- ``key`` is an ordinary
    English word, and a TOML parse error says it. It is anchored on ``?``/``&``
    precisely so prose survives.
    """
    intact = (
        "Model discovery failed (HTTPStatusError). Check the endpoint. "
        "Details are in Logs (F8). Expected key but found newline at line 3"
    )

    assert redact_secret_text(intact) == intact


def test_failure_status_text_keeps_type_name_only_copy_unchanged() -> None:
    """AC-4: the TASK-23108 call sites must read exactly as they did."""

    assert failure_status_text(
        "Model discovery failed",
        ValueError("secret=sk-live-abc123"),
        next_step="Check the endpoint.",
    ) == (
        "Model discovery failed (ValueError). Check the endpoint. "
        "Details are in Logs (F3)."
    )


def test_adapter_rejects_non_mapping_toml():
    adapter = SettingsConfigAdapter()

    result = adapter.validate_raw_toml('"not a mapping"')

    assert not result.valid
    assert "top-level TOML value must be a table" in result.message


def test_adapter_rejects_scalar_like_toml_with_table_message():
    adapter = SettingsConfigAdapter()

    for value in (
        "42",
        "true",
        "[1, 2]",
        "nan",
        "inf",
        "0xDEADBEEF",
        "1979-05-27",
        "1979-05-27T07:32:00Z",
    ):
        result = adapter.validate_raw_toml(value)

        assert not result.valid
        assert "top-level TOML value must be a table" in result.message


def test_adapter_accepts_table_headers_before_scalar_fallback():
    adapter = SettingsConfigAdapter()

    for value in ("[section]", "[[items]]"):
        result = adapter.validate_raw_toml(value)

        assert result.valid


def test_adapter_validate_config_file_rejects_corrupt_toml(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text('[chat_defaults\nprovider = "OpenAI"\n', encoding="utf-8")

    result = SettingsConfigAdapter().validate_config_file(config_path)

    assert not result.valid
    assert "Expected" in result.message or "Invalid" in result.message


def test_adapter_save_values_attempts_all_keys_when_one_save_fails(monkeypatch):
    calls = []

    def fake_save(section, key, value):
        calls.append((section, key, value))
        return key != "provider"

    monkeypatch.setattr(
        "tldw_chatbook.UI.Settings_Modules.settings_config_adapter.save_setting_to_cli_config",
        fake_save,
    )

    result = SettingsConfigAdapter().save_values(
        "chat_defaults",
        {"provider": "bad", "model": "still-attempted"},
    )

    assert not result
    assert calls == [
        ("chat_defaults", "provider", "bad"),
        ("chat_defaults", "model", "still-attempted"),
    ]


def test_adapter_save_sections_batches_sections(monkeypatch):
    calls = []

    def fake_save(section_values):
        calls.append(section_values)
        return True

    monkeypatch.setattr(
        "tldw_chatbook.UI.Settings_Modules.settings_config_adapter.save_settings_to_cli_config",
        fake_save,
    )

    assert SettingsConfigAdapter().save_sections(
        {
            "console": {"collapse_large_pastes": False},
            "chat_defaults": {"streaming": False},
        }
    )

    assert calls == [
        {
            "console": {"collapse_large_pastes": False},
            "chat_defaults": {"streaming": False},
        }
    ]


@pytest.mark.asyncio
@private_profile_test
def test_settings_console_default_max_tokens_rejects_raw_zero(request):
    screen = SettingsScreen(_build_test_app())

    # TASK-33002.1: the error names the field by its table label.
    with pytest.raises(ValueError, match="^Max tokens must"):
        screen._normalise_console_default_max_tokens(0)


@pytest.mark.asyncio
@private_profile_test
def test_settings_optional_int_defaults_load_invalid_values_as_blank(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"seed": "not-an-int", "top_k": "not-an-int"}
    screen = SettingsScreen(app)

    assert screen._loaded_console_default_seed() == ""
    assert screen._loaded_console_default_top_k() == ""


@pytest.mark.asyncio
@private_profile_test
async def test_settings_defaults_to_overview_category(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-category-overview")
        text = _visible_text(screen)

        assert "Overview" in text
        # task-1369: the lead readiness section is titled "Status" now.
        assert "Status" in text
        assert "Storage" in text
        assert "Privacy" in text
        # The console paste-collapse row lives behind the "Where changes
        # happen" disclosure on the task-1369 overview card.
        assert "Where changes happen" in text


@pytest.mark.bootstrap_profile
def test_settings_ownership_records_cover_categories_and_runtime_boundaries():
    # TASK-15512: real-app mount + guarded config loader under the per-test
    # sandbox trips the config-participant admission; keep the
    # collection-time profile (same enrollment as the four tests above).
    app = _build_test_app()
    screen = SettingsScreen(app)

    records = screen._category_ownership_records()
    records_by_category = {record.category: record for record in records}

    assert set(records_by_category) == {
        summary.category for summary in screen._category_summaries()
    }
    assert all(
        record.__class__.__name__ == "SettingsOwnershipRecord" for record in records
    )
    assert records_by_category[
        SettingsCategoryId.PROVIDERS_MODELS
    ].owns_config_sections == (
        "chat_defaults.provider",
        "chat_defaults.model",
        "api_settings.<provider>.endpoint",
        "api_settings.<provider>.api_key",
        "api_settings.<provider>.api_key_env_var",
        "api_settings.<provider>.api_mode",
        "api_settings.<provider>.model_defaults.<model>",
        # task-15512: added by 2d88425ba (conversation memory and compaction
        # controls), which gave this category a genuinely new owned section --
        # the screen writes it at `_save_provider_category` -- but left this
        # exhaustive tuple behind. Stale contract, not a product change.
        "model_capabilities.models.<model>.context_window",
        # task-15512 re-triage: added by 2bb226428b (manual prompt-cache
        # snapshots in Models and Settings) -- the screen writes both at
        # `_save_provider_category` -- with the tuple left behind again.
        # Same stale-contract class, not a product change.
        "llamacpp_snapshots.enabled",
        "llamacpp_snapshots.keep_count",
    )
    assert records_by_category[
        SettingsCategoryId.CONSOLE_BEHAVIOR
    ].owns_config_sections == (
        "console.rail_layout_scope",
        "console.stack_collapsed_rail_labels",
        "console.exchange_capture",
        "console.exchange_capture_detail",
        "console.exchange_capture_pii_redaction",
        "console.trace_viewer_profile",
        "console.trace_viewer_profile_version",
        "console.show_model_thinking",
        "console.thinking_history_policy_default",
        "console.collapse_large_pastes",
        "console.paste_collapse_threshold",
        "console.max_parallel_runs",
        # TASK-18600: the five user-facing agent run-budget limits.
        "console.agent_max_*",
        # Side-chat phase 2 (task-2): ephemeral selection side-chat prefs.
        "console.sidechat_model",
        "console.sidechat_prompt_template",
        "console.background_effects.*",
        "console.os_notifications.*",
        "console.audio_notifications.*",
        # task-15512: same commit as the context-window entry above
        # (2d88425ba) -- new owned sections, tuple left behind.
        "console.conversation_budget_*",
        "console.compaction_*",
        "chat_defaults.streaming",
        "chat_defaults.temperature",
        "chat_defaults.top_p",
        "chat_defaults.max_tokens",
    )
    storage_record = records_by_category[SettingsCategoryId.STORAGE]
    assert storage_record.writes_allowed is True
    assert "database.media_db_path" in storage_record.owns_config_sections
    assert "restart" in storage_record.recovery_copy.lower()
    assert not storage_record.read_only_reason

    overview = records_by_category[SettingsCategoryId.OVERVIEW]
    boundary_text = " ".join(
        (
            overview.boundary_copy,
            overview.recovery_copy,
            *overview.reads_runtime_state_from,
        )
    )
    for owner in ("Console", "MCP", "ACP", "sync", "workspace"):
        assert owner in boundary_text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_ownership_rows_are_sourced_from_record(request):
    app = _build_test_app()
    screen = SettingsScreen(app)

    ownership = screen._ownership_record(SettingsCategoryId.OVERVIEW)
    rows = dict(screen._overview_ownership_rows())
    rendered_copy = " ".join(rows.values())

    for boundary in ownership.boundary_copy.split("; "):
        assert boundary in rendered_copy
    assert rows["Recovery"] == ownership.recovery_copy


def test_settings_server_sync_workspace_source_contracts_are_explicit():
    contracts = dict(
        settings_screen_module.SETTINGS_SERVER_SYNC_WORKSPACE_SOURCE_CONTRACTS
    )

    assert "runtime_policy.types.RuntimeSourceState" in contracts["Server profile"]
    assert (
        "runtime_policy.server_context.RuntimeServerContextProvider"
        in contracts["Server profile"]
    )
    assert (
        "Sync_Interop.sync_scope_service.SyncScopeService" in contracts["Sync safety"]
    )
    assert (
        "Chat.console_chat_store.ConsoleChatStore.workspace_context"
        in contracts["Workspace context"]
    )
    assert (
        "Workspaces.display_state.LIBRARY_WORKSPACE_VISIBILITY_COPY"
        in contracts["Workspace context"]
    )
    assert "Workspaces.models.WorkspaceTransferPolicy" in contracts["Handoff policy"]
    assert (
        "ACP_Interop.runtime_session.ACPRuntimeSessionState"
        in contracts["ACP handoff readiness"]
    )


@pytest.mark.asyncio
@private_profile_test
def test_settings_domain_category_contracts_are_explicit_about_mutation_scope(request):
    app = _build_test_app()
    screen = SettingsScreen(app)
    contracts = {
        contract.category: contract for contract in screen._domain_category_contracts()
    }
    expected_categories = {
        SettingsCategoryId.LIBRARY_RAG,
        SettingsCategoryId.ARTIFACTS,
        SettingsCategoryId.PERSONAS,
        SettingsCategoryId.SKILLS,
        SettingsCategoryId.SCHEDULES,
        SettingsCategoryId.DREAMS,
        SettingsCategoryId.GUARDIAN,
        SettingsCategoryId.WATCHLISTS,
        SettingsCategoryId.WORKFLOWS,
        SettingsCategoryId.ACP_DEFAULTS,
        SettingsCategoryId.IMAGE_GENERATION,
        SettingsCategoryId.VIDEO_GENERATION,
    }
    # These Domain Defaults members own configuration that Settings persists.
    mutable_categories = {
        SettingsCategoryId.LIBRARY_RAG,
        SettingsCategoryId.SCHEDULES,
        SettingsCategoryId.DREAMS,
        SettingsCategoryId.GUARDIAN,
        SettingsCategoryId.IMAGE_GENERATION,
        SettingsCategoryId.VIDEO_GENERATION,
    }

    assert set(contracts) == expected_categories
    for category in expected_categories:
        contract = contracts[category]
        assert contract.owner_destination
        assert contract.source_of_truth
        assert contract.follow_up
        if category in mutable_categories:
            assert contract.settings_can_mutate is True
        else:
            assert contract.settings_can_mutate is False

    library_contract = contracts[SettingsCategoryId.LIBRARY_RAG]
    library_copy = " ".join(
        (
            *(value for _label, value in library_contract.rows),
            library_contract.follow_up,
        )
    )
    assert "citations" in library_copy
    assert "snippets" in library_copy
    assert "active RAG profile" in library_copy

    schedules_contract = contracts[SettingsCategoryId.SCHEDULES]
    assert schedules_contract.owner_destination == "Settings"
    assert "briefing_schedules_enabled" in " ".join(schedules_contract.source_of_truth)


def _painted_settings_widget(screen, widget) -> str:
    """Return normalized text actually painted inside one widget's region."""
    strips = screen._compositor.render_strips()
    return " ".join(
        "\n".join(
            "".join(segment.text for segment in strips[row])[
                widget.region.x : widget.region.x + widget.region.width
            ]
            for row in range(
                widget.region.y,
                min(widget.region.y + widget.region.height, len(strips)),
            )
        ).split()
    )


def _seed_active_config(request, text: str) -> Path:
    """Write ``text`` to the selected profile's config file and reload it.

    TASK-36381: config is bound to one profile per process (ADR-126), so a
    test seeds the selected file; pointing TLDW_CONFIG_PATH at another file
    makes the next config read raise ``raw_source_selection_changed``. Only
    a private-profile child may do this: anywhere else the selected file is
    the session's shared config.toml.
    """
    assert is_private_profile_child(request), "needs @private_profile_test"
    config_path = Path(config_module.get_cli_config_path())
    config_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    config_path.write_text(text, encoding="utf-8")
    config_module.load_settings(force_reload=True)
    return config_path


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(180, 50), (100, 30)])
@private_profile_test
async def test_settings_schedules_gate_is_painted_and_persists_recovery_action(
    request, size
):
    """F4 Settings owns the global gate at normal and compact sizes."""
    _seed_active_config(request, "[scheduling]\nbriefing_schedules_enabled = false\n")

    app = _build_test_app()
    app.apply_briefing_schedules_enabled(False)
    assert app.scheduler_loop.queue.briefing_projection is None
    host = StyledSettingsDestinationHarness(app, "settings")
    async with host.run_test(size=size) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.SCHEDULES,
            selector="#settings-briefing-schedules-toggle",
        )

        status = screen.query_one("#settings-briefing-schedules-status", Static)
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        button.active_effect_duration = 0
        status_painted = _painted_settings_widget(screen, status)
        assert "Global briefing schedules: Disabled" in status_painted
        assert "Watchlist schedules stay saved but inactive" in status_painted
        assert "Chatbook is open" in status_painted
        assert button in screen._compositor.visible_widgets
        assert "Enable scheduled briefings" in str(button.label)
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        detail = screen.query_one("#settings-detail-pane-body", VerticalScroll)
        detail.scroll_to_widget(button, animate=False, immediate=True)
        await pilot.pause()
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        # Keyboard activation follows current focus through layout updates;
        # Pilot.click snapshots coordinates before yielding to those updates.
        button.active_effect_duration = 0
        button.focus()
        await pilot.pause()
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        assert button.has_focus
        assert button in screen._compositor.visible_widgets
        assert not button.disabled
        await pilot.press("enter")
        await _wait_for_settings_text(
            screen, pilot, "Global briefing schedules: Enabled", timeout=30.0
        )
        status = screen.query_one("#settings-briefing-schedules-status", Static)
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        detail.scroll_to_widget(status, animate=False, immediate=True, top=True)
        await pilot.pause()

        status_painted = _painted_settings_widget(screen, status)
        assert "Global briefing schedules: Enabled" in status_painted
        assert "Watchlists → Briefings" in status_painted
        assert "Disable scheduled briefings" in str(button.label)
        assert button.disabled is False
        assert app.scheduler_loop.queue.briefing_projection is not None
        assert (
            config_module.get_cli_setting(
                "scheduling", "briefing_schedules_enabled", False
            )
            is True
        )

        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        detail = screen.query_one("#settings-detail-pane-body", VerticalScroll)
        detail.scroll_to_widget(button, animate=False, immediate=True)
        await pilot.pause()
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        # Keyboard activation follows current focus through layout updates;
        # Pilot.click snapshots coordinates before yielding to those updates.
        button.active_effect_duration = 0
        button.focus()
        await pilot.pause()
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        assert button.has_focus
        assert button in screen._compositor.visible_widgets
        assert not button.disabled
        await pilot.press("enter")
        await _wait_for_settings_text(
            screen, pilot, "Global briefing schedules: Disabled", timeout=30.0
        )
        status = screen.query_one("#settings-briefing-schedules-status", Static)
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        detail.scroll_to_widget(status, animate=False, immediate=True, top=True)
        await pilot.pause()

        status_painted = _painted_settings_widget(screen, status)
        assert "Global briefing schedules: Disabled" in status_painted
        assert "Enable scheduled briefings" in str(button.label)
        assert button.disabled is False
        assert app.scheduler_loop.queue.briefing_projection is None

    assert (
        config_module.get_cli_setting("scheduling", "briefing_schedules_enabled", True)
        is False
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_schedules_gate_reports_durable_cache_publish_failure(
    request, monkeypatch
):
    """A replaced config is reported as saved even when live publish fails."""
    config_path = _seed_active_config(
        request, "[scheduling]\nbriefing_schedules_enabled = false\n"
    )
    assert (
        config_module.get_cli_setting("scheduling", "briefing_schedules_enabled", True)
        is False
    )

    app = _build_test_app()
    app.apply_briefing_schedules_enabled(False)
    assert app.scheduler_loop.queue.briefing_projection is None
    apply_live_gate = Mock(wraps=app.apply_briefing_schedules_enabled)
    monkeypatch.setattr(app, "apply_briefing_schedules_enabled", apply_live_gate)
    failure_detail = f"private cache failure at {config_path}"

    def fail_runtime_config_publish(*_args, **_kwargs):
        raise RuntimeError(failure_detail)

    monkeypatch.setattr(
        config_module,
        "_publish_runtime_config_unlocked",
        fail_runtime_config_publish,
    )

    host = StyledSettingsDestinationHarness(app, "settings")
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.SCHEDULES,
            selector="#settings-briefing-schedules-toggle",
        )
        status = screen.query_one("#settings-briefing-schedules-status", Static)
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)

        assert await pilot.click(button)
        await host.workers.wait_for_complete()
        await pilot.pause()

        status_painted = _painted_settings_widget(screen, status)
        expected = (
            "Global briefing schedules were saved to disk as Enabled, but are "
            "not active in this run. Restart Chatbook to apply the saved gate."
        )
        assert status_painted == expected
        assert button in screen._compositor.visible_widgets
        assert button.disabled is True
        assert str(button.label) == "Enable scheduled briefings"
        assert failure_detail not in status_painted
        assert str(config_path) not in status_painted

    saved = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert saved["scheduling"]["briefing_schedules_enabled"] is True
    assert app.scheduler_loop.queue.briefing_projection is None
    apply_live_gate.assert_not_called()


@pytest.mark.asyncio
@private_profile_test
async def test_settings_schedules_gate_says_a_refused_store_is_not_live(request):
    """TASK-47540: a refused scheduled-tasks store is not reported as applied."""
    _seed_active_config(request, "[scheduling]\nbriefing_schedules_enabled = false\n")
    app = _build_test_app()
    app.scheduler_loop = None
    app.schedules_storage_unavailable_reason = "storage_scope_not_enrolled"

    host = StyledSettingsDestinationHarness(app, "settings")
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.SCHEDULES,
            selector="#settings-briefing-schedules-toggle",
        )
        status = screen.query_one("#settings-briefing-schedules-status", Static)
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        assert await pilot.click(button)
        await host.workers.wait_for_complete()
        await pilot.pause()
        painted = _painted_settings_widget(screen, status)
        assert "saved to disk as Enabled" in painted
        assert "not active in this run" in painted
        assert "Schedules is unavailable" in painted
        assert button.disabled is True


@pytest.mark.asyncio
@private_profile_test
async def test_settings_schedules_gate_disables_retry_after_live_apply_failure(
    request, monkeypatch
):
    """A restart-required gate cannot be inverted by a second press."""
    config_path = _seed_active_config(
        request, "[scheduling]\nbriefing_schedules_enabled = false\n"
    )

    app = _build_test_app()
    app.apply_briefing_schedules_enabled(False)
    assert app.scheduler_loop.queue.briefing_projection is None
    failure_detail = f"private live apply failure at {config_path}"
    apply_live_gate = Mock(side_effect=RuntimeError(failure_detail))
    monkeypatch.setattr(app, "apply_briefing_schedules_enabled", apply_live_gate)

    host = StyledSettingsDestinationHarness(app, "settings")
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.SCHEDULES,
            selector="#settings-briefing-schedules-toggle",
        )
        status = screen.query_one("#settings-briefing-schedules-status", Static)
        button = screen.query_one("#settings-briefing-schedules-toggle", Button)
        button.active_effect_duration = 0
        real_atomic_write = config_module.atomic_private_write_text
        writes = []

        def counted_atomic_write(*args, **kwargs):
            writes.append(args[0])
            return real_atomic_write(*args, **kwargs)

        monkeypatch.setattr(
            config_module, "atomic_private_write_text", counted_atomic_write
        )

        assert await pilot.click(button)
        await host.workers.wait_for_complete()
        await pilot.pause()

        first_saved = tomllib.loads(config_path.read_text(encoding="utf-8"))
        first_runtime_projection = app.scheduler_loop.queue.briefing_projection
        first_apply_count = apply_live_gate.call_count
        first_write_count = len(writes)
        first_disabled = button.disabled
        first_visible = button in screen._compositor.visible_widgets
        first_label = str(button.label)
        first_status = _painted_settings_widget(screen, status)

        second_clicked = await pilot.click(button)
        await host.workers.wait_for_complete()
        await pilot.pause()

        expected = (
            "Global briefing schedules were saved to disk as Enabled, but are "
            "not active in this run. Restart Chatbook to apply the saved gate."
        )
        assert first_saved["scheduling"]["briefing_schedules_enabled"] is True
        assert first_runtime_projection is None
        assert first_apply_count == 1
        assert first_write_count == 1
        assert first_visible is True
        assert first_disabled is True
        assert first_label == "Enable scheduled briefings"
        assert first_status == expected
        assert failure_detail not in first_status
        assert str(config_path) not in first_status
        assert second_clicked is True
        saved = tomllib.loads(config_path.read_text(encoding="utf-8"))
        assert saved["scheduling"]["briefing_schedules_enabled"] is True
        assert app.scheduler_loop.queue.briefing_projection is None
        assert apply_live_gate.call_count == 1
        assert len(writes) == 1


def test_settings_domain_category_ids_are_derived_from_contract_mapping():
    assert settings_screen_module.DOMAIN_SETTINGS_CATEGORY_IDS == frozenset(
        settings_screen_module.DOMAIN_CONTRACT_BY_CATEGORY
    )


@pytest.mark.asyncio
@private_profile_test
async def test_video_generation_category_is_final_domain_default_and_count_matches_rail(
    request,
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _settle_settings_mount_storm(pilot)

        domain_categories = dict(screen._category_groups())["Domain Defaults"]
        assert domain_categories[-1] is SettingsCategoryId.VIDEO_GENERATION

        toggle = screen.query_one("#settings-category-group-domain-defaults", Button)
        assert str(len(domain_categories)) in str(toggle.label)
        toggle.press()
        await pilot.pause()

        rendered_categories = {
            SettingsCategoryId(str(button.id).removeprefix("settings-category-"))
            for button in screen.query(".settings-category-button")
            if button.display
            and str(button.id).removeprefix("settings-category-")
            in {category.value for category in domain_categories}
        }
        assert rendered_categories == set(domain_categories)


@pytest.mark.asyncio
@private_profile_test
async def test_video_gen_filter_exposes_category_and_enter_opens_existing_panel(
    request,
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _settle_settings_mount_storm(pilot)

        await pilot.press("/")
        await _wait_for_settings_search_focus(screen, pilot)
        await pilot.press(*"Video Gen")
        await pilot.pause()

        category_button = screen.query_one(
            "#settings-category-video_generation", Button
        )
        assert category_button.display

        await pilot.press("enter")
        # TASK-32926: wait for the off-thread config load, not just the panel.
        await _wait_for_selector(screen, pilot, "#settings-videogen-default_backend")

        text = _visible_text(screen)
        assert "ComfyUI (local server)" in text
        assert "Base URL" in text
        assert "Default workflow" in text
        assert "Timeout (seconds)" in text
        assert "Console owns this; Settings only shows it" in str(
            screen.query_one("#settings-boundary-note", Static).renderable
        )


@private_profile_test
@pytest.mark.asyncio
async def test_invalid_video_gen_draft_never_invokes_save_worker(
    request,
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.VIDEO_GENERATION.value)
        # TASK-32926: wait for the off-thread config load, not just the panel.
        await _wait_for_selector(screen, pilot, "#settings-videogen-default_backend")
        draft = SettingsDraft(category=SettingsCategoryId.VIDEO_GENERATION)
        draft.set_value("retention_ttl_hours", None, 0)
        screen._settings_drafts[SettingsCategoryId.VIDEO_GENERATION] = draft

        with patch.object(screen, "_settings_save_video_gen_worker") as worker:
            screen._handle_video_gen_save()

        worker.assert_not_called()


def test_settings_domain_contract_mapping_rejects_duplicate_categories():
    contract = settings_screen_module.SETTINGS_DOMAIN_CATEGORY_CONTRACTS[0]

    with pytest.raises(ValueError, match="Duplicate Settings domain category"):
        settings_screen_module._build_domain_contract_by_category((contract, contract))


@pytest.mark.asyncio
@private_profile_test
def test_settings_domain_categories_are_grouped_and_have_ownership_records(request):
    app = _build_test_app()
    screen = SettingsScreen(app)
    domain_categories = {
        SettingsCategoryId.LIBRARY_RAG,
        SettingsCategoryId.ARTIFACTS,
        SettingsCategoryId.PERSONAS,
        SettingsCategoryId.SKILLS,
        SettingsCategoryId.SCHEDULES,
        SettingsCategoryId.DREAMS,
        SettingsCategoryId.GUARDIAN,
        SettingsCategoryId.WATCHLISTS,
        SettingsCategoryId.WORKFLOWS,
        SettingsCategoryId.ACP_DEFAULTS,
    }

    grouped_categories = {
        category
        for _group_name, category_ids in screen._category_groups()
        for category in category_ids
    }
    records = {
        record.category: record for record in screen._category_ownership_records()
    }

    assert domain_categories <= grouped_categories
    assert domain_categories <= set(records)
    mutable_config_sections = {
        SettingsCategoryId.SCHEDULES: ("scheduling.briefing_schedules_enabled",),
        SettingsCategoryId.DREAMS: (
            "dreams.enabled",
            "dreams.provider",
            "dreams.model",
            "dreams.region",
        ),
        SettingsCategoryId.GUARDIAN: ("guardian.enabled",),
    }
    for category in domain_categories:
        record = records[category]
        if category is SettingsCategoryId.LIBRARY_RAG:
            assert record.writes_allowed
            assert "active RAG profile" in " ".join(record.owns_config_sections)
        elif category in mutable_config_sections:
            assert record.writes_allowed
            assert not record.read_only_reason
            assert record.owns_config_sections == mutable_config_sections[category]
        else:
            assert not record.writes_allowed
            assert record.read_only_reason
        assert record.recovery_copy
        assert record.runtime_owner


def _wire_rag_profile_adapter(monkeypatch, tmp_path, *, active_id=None):
    """Point the Settings RAG adapter at an isolated profile store for a test.

    Returns (manager, profile) where `profile` is a writable clone of the
    `hybrid_basic` builtin, already the active profile.
    """
    from tldw_chatbook.RAG_Search.config_profiles import ConfigProfileManager
    import tldw_chatbook.UI.Screens.settings_rag_profile_adapter as rag_adapter_module

    mgr = ConfigProfileManager(profiles_dir=tmp_path / "profiles")
    profile = mgr.clone_profile("hybrid_basic", "My RAG")
    mgr.save_profile(profile)
    state = {"active": active_id or profile.id}
    monkeypatch.setattr(rag_adapter_module, "_manager", lambda: mgr, raising=False)
    monkeypatch.setattr(
        rag_adapter_module, "_active_profile_id", lambda: state["active"], raising=False
    )
    return mgr, profile, state


@pytest.mark.asyncio
@private_profile_test
async def test_settings_library_rag_renders_guided_defaults_and_validates(
    request, monkeypatch, tmp_path
):
    mgr, profile, _state = _wire_rag_profile_adapter(monkeypatch, tmp_path)
    search = profile.rag_config.search
    search.default_search_mode = "semantic"
    search.default_top_k = 10
    search.score_threshold = 0.0
    search.include_citations = True
    search.citation_style = "inline"
    search.snippet_max_chars = 240
    search.max_context_size = 16000
    search.fts_top_k = 10
    search.vector_top_k = 10
    search.hybrid_alpha = 0.5
    mgr.save_profile(profile)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-library-rag")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "RAG" in text
        # task-3/SP3: "Search defaults" became the "Search" Collapsible group
        # title (with Embedding/Chunking/Vector store/Reranking groups added
        # alongside it). Structural check on the Collapsible itself (not just
        # substring-in-rendered-text) so this can't false-pass on the word
        # "Search" appearing somewhere else in the pane.
        assert (
            screen.query_one("#settings-library-rag-search-group", Collapsible).title
            == "Search"
        )
        assert "Citation and snippets" in text
        assert "Preview defaults" in text
        assert "Semantic search | 10 results | Inline citations" in text
        assert "Context budget: 16000 chars" in text
        assert "Config keys" in text
        assert "10 editable defaults in the active RAG profile" in text
        assert "AppRAGSearchConfig" not in text
        assert (
            screen.query_one("#settings-library-rag-search-mode", Select).value
            == "semantic"
        )
        assert (
            screen.query_one("#settings-library-rag-default-top-k", Input).value == "10"
        )
        assert (
            screen.query_one("#settings-library-rag-snippet-max-chars", Input).value
            == "240"
        )
        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert screen.query_one("#settings-revert-category", Button).disabled is True

        top_k = screen.query_one("#settings-library-rag-default-top-k", Input)
        top_k.value = "12"
        screen.handle_library_rag_default_top_k_changed(
            Input.Changed(top_k, top_k.value)
        )
        assert screen.query_one("#settings-save-category", Button).disabled is False
        assert "Unsaved" in _visible_text(screen)

        snippet = screen.query_one("#settings-library-rag-snippet-max-chars", Input)
        snippet.value = "20"
        screen.handle_library_rag_snippet_max_chars_changed(
            Input.Changed(snippet, snippet.value)
        )
        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert "Snippet characters" in _visible_text(screen)
        assert snippet.has_class("settings-invalid-input")

        snippet.value = "360"
        screen.handle_library_rag_snippet_max_chars_changed(
            Input.Changed(snippet, snippet.value)
        )
        assert not snippet.has_class("settings-invalid-input")
        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Library/RAG defaults saved.")

    # Reload from disk via a FRESH manager over the same dir to confirm the
    # active profile's file (not AppRAGSearchConfig) is what was written.
    from tldw_chatbook.RAG_Search.config_profiles import ConfigProfileManager

    mgr2 = ConfigProfileManager(profiles_dir=mgr.profiles_dir)
    saved_search = mgr2.get_profile(profile.id).rag_config.search
    assert saved_search.default_top_k == 12
    assert saved_search.snippet_max_chars == 360


@pytest.mark.asyncio
@private_profile_test
async def test_settings_library_rag_inspector_uses_shortened_terse_guidance(
    request, monkeypatch, tmp_path
):
    """UX review item 9 (Scope Inspector clipping): the guidance rows were
    shortened so the "Citations" sentence (the row that clipped mid-word at
    the pane's unscrolled fold, "...source markers when") completes before
    the fold. Regression-locks the new wording and that the old, longer
    prose is gone."""
    _wire_rag_profile_adapter(monkeypatch, tmp_path)
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-library-rag")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "Control guide" in text
        assert "Citations: adds source markers to answers when supported" in text
        assert (
            "sets whether future RAG answers include source markers when supported"
            not in text
        )
        assert "Hybrid balance: 0.0=keyword, 1.0=semantic" in text
        assert "Config keys: 10 editable defaults in the active RAG profile" in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_library_rag_reranker_warning_shown_for_a_warning_triggering_draft(
    request, monkeypatch, tmp_path
):
    """task-3 review Finding 1(c): the reranker top-k vs default-results
    advisory becomes visible once a draft triggers it and clears once it no
    longer does -- and never affects the Save gate (advisory only, see
    _library_rag_soft_warnings)."""
    mgr, profile, _state = _wire_rag_profile_adapter(monkeypatch, tmp_path)
    default_top_k = profile.rag_config.search.default_top_k

    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-library-rag")
        screen = _active_destination_screen(host)

        warning = screen.query_one("#settings-library-rag-reranker-warning", Static)
        assert warning.display is False
        assert "exceeds default results" not in _visible_text(screen)

        enable_checkbox = screen.query_one(
            "#settings-library-rag-enable-reranking", Checkbox
        )
        screen.handle_library_rag_enable_reranking_changed(
            Checkbox.Changed(enable_checkbox, True)
        )

        top_k_input = screen.query_one("#settings-library-rag-reranker-top-k", Input)
        over_default = default_top_k + 50
        top_k_input.value = str(over_default)
        screen.handle_library_rag_reranker_top_k_changed(
            Input.Changed(top_k_input, top_k_input.value)
        )

        assert warning.display is True
        visible_text = _visible_text(screen)
        assert str(over_default) in visible_text
        assert "exceeds default results" in visible_text
        # Advisory only -- must never affect the Save gate.
        assert screen.query_one("#settings-save-category", Button).disabled is False

        # Back within range -> the advisory clears.
        top_k_input.value = str(default_top_k)
        screen.handle_library_rag_reranker_top_k_changed(
            Input.Changed(top_k_input, top_k_input.value)
        )
        assert warning.display is False
        assert "exceeds default results" not in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_library_rag_sync_clamps_invalid_select_values(
    request, monkeypatch, tmp_path
):
    mgr, profile, _state = _wire_rag_profile_adapter(monkeypatch, tmp_path)
    profile.rag_config.search.default_search_mode = "not-a-mode"
    profile.rag_config.search.citation_style = "not-a-style"
    mgr.save_profile(profile)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-library-rag")
        screen = _active_destination_screen(host)

        screen._sync_library_rag_widgets()

        assert (
            screen.query_one("#settings-library-rag-search-mode", Select).value
            == "semantic"
        )
        assert (
            screen.query_one("#settings-library-rag-citation-style", Select).value
            == "inline"
        )


def test_settings_library_rag_save_uses_exclusive_thread_worker():
    worker = SettingsScreen.__dict__["_settings_save_library_rag_worker"]
    source = inspect.getsource(SettingsScreen)

    assert getattr(worker, "__wrapped__", None) is not None
    # TASK-19559: the group is now explicit, so this worker cancels only
    # its own predecessor rather than every other exclusive worker on the
    # Settings screen (Textual puts an ungrouped exclusive worker in the
    # shared "default" group).
    assert (
        '@work(exclusive=True, group="settings-save-library-rag", thread=True)\n'
        "    def _settings_save_library_rag_worker"
    ) in source


@pytest.mark.asyncio
@private_profile_test
async def test_settings_appearance_renders_guided_defaults_and_validates(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["general"] = {
        "default_theme": "textual-dark",
        "palette_theme_limit": 1,
    }
    app.app_config["web_server"] = {"font_size": 12}
    app.app_config["appearance"] = {
        "density": "normal",
        "console_transcript_style": "role_accents",
        "animations_enabled": True,
        "smooth_scrolling": True,
    }
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "Appearance" in text
        assert "Global visual defaults" in text
        assert "Theme owns: full theme editing" in text
        assert "Save targets: general, web_server, appearance, and library" in text
        assert "Open Theme" in text
        # TASK-32948: the theme is a read-only row; the picker owns choosing.
        assert not screen.query("#settings-appearance-theme")
        assert screen.query("#settings-appearance-theme-summary")
        assert (
            screen.query_one("#settings-appearance-palette-theme-limit", Input).value
            == "1"
        )
        assert screen.query_one("#settings-appearance-font-size", Input).value == "12"
        assert (
            screen.query_one("#settings-appearance-density", Select).value == "normal"
        )
        transcript_style = screen.query_one(
            "#settings-appearance-transcript-style", Select
        )
        assert transcript_style.value == "role_accents"
        assert (
            screen.query_one("#settings-appearance-animations-enabled", Checkbox).value
            is True
        )
        # Smooth scrolling renders as a label-cycling toggle Button (not a
        # Checkbox) — the label comes from _appearance_bool_label.
        assert (
            str(screen.query_one("#settings-appearance-smooth-scrolling", Button).label)
            == "Enabled"
        )
        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert screen.query_one("#settings-revert-category", Button).disabled is True

        palette_limit = screen.query_one(
            "#settings-appearance-palette-theme-limit", Input
        )
        palette_limit.value = "5"
        screen.handle_appearance_palette_theme_limit_changed(
            Input.Changed(palette_limit, palette_limit.value)
        )
        expression_mode = screen.query_one(
            "#settings-appearance-character-expression-mode", Select
        )
        assert expression_mode.value == "dynamic"
        expression_mode.value = "static"
        screen.handle_appearance_character_expression_mode_changed(
            Select.Changed(expression_mode, "static")
        )
        assert "Change expressions without playing animations" in _visible_text(screen)
        transcript_style.value = "immersive_rp"
        screen.handle_appearance_transcript_style_changed(
            Select.Changed(transcript_style, transcript_style.value)
        )

        assert screen.query_one("#settings-save-category", Button).disabled is False
        assert "Unsaved" in _visible_text(screen)

        font_size = screen.query_one("#settings-appearance-font-size", Input)
        font_size.value = "99"
        screen.handle_appearance_font_size_changed(
            Input.Changed(font_size, font_size.value)
        )

        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert "Font size" in _visible_text(screen)
        assert font_size.has_class("settings-invalid-input")

        font_size.value = "14"
        screen.handle_appearance_font_size_changed(
            Input.Changed(font_size, font_size.value)
        )
        assert not font_size.has_class("settings-invalid-input")

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Appearance defaults saved.")

    assert saved
    # Spec §8 (TASK-32948): Appearance never writes the launch default.
    assert "default_theme" not in saved[-1]["general"]
    assert saved[-1]["general"]["palette_theme_limit"] == 5
    assert saved[-1]["web_server"]["font_size"] == 14
    assert saved[-1]["appearance"]["density"] == "normal"
    assert saved[-1]["appearance"]["console_transcript_style"] == "immersive_rp"
    assert saved[-1]["appearance"]["character_expression_mode"] == "static"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_appearance_reads_ascii_glyphs_from_fresh_config(request):
    original = "[appearance]\nascii_glyphs = true\n"
    config_path = _seed_active_config(request, original)

    app = _build_test_app()

    assert config_module.get_cli_setting("appearance", "ascii_glyphs", False) is True
    assert app.app_config.get("appearance", {}).get("ascii_glyphs") is True

    host = StyledSettingsDestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)
        toggle = screen.query_one("#settings-appearance-ascii-glyphs", Button)

        assert str(toggle.label) == "Enabled"
        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert config_path.read_text(encoding="utf-8") == original

        detail = screen.query_one("#settings-detail-pane-body", VerticalScroll)
        detail.scroll_to_widget(toggle, animate=False)
        await pilot.pause()
        assert await pilot.click(toggle, offset=(toggle.region.width // 2, 0))
        assert str(toggle.label) == "Disabled"

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(
            screen, pilot, "Appearance defaults saved.", timeout=30.0
        )

    assert config_module.get_cli_setting("appearance", "ascii_glyphs", True) is False
    assert (
        config_module.load_settings(force_reload=True)["appearance"]["ascii_glyphs"]
        is False
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_appearance_defaults_ascii_glyphs_off_in_fresh_config(
    request,
):
    original = ""
    config_path = _seed_active_config(request, original)

    app = _build_test_app()

    assert config_module.get_cli_setting("appearance", "ascii_glyphs", True) is False
    assert app.app_config["appearance"]["ascii_glyphs"] is False

    host = StyledSettingsDestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)

        assert (
            str(screen.query_one("#settings-appearance-ascii-glyphs", Button).label)
            == "Disabled"
        )
        assert screen.query_one("#settings-save-category", Button).disabled is True

    assert config_path.read_text(encoding="utf-8") == original


@pytest.mark.asyncio
@private_profile_test
async def test_settings_appearance_save_signals_live_console_refresh(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["appearance"] = {"console_transcript_style": "neutral"}
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)
        refresh_signals = []

        def broken_refresh(generation):
            refresh_signals.append(generation)
            raise RuntimeError("broken Console refresh hook")

        monkeypatch.setattr(
            screen,
            "request_console_appearance_refresh",
            broken_refresh,
            raising=False,
        )
        screen._apply_appearance_save_result(
            True,
            {"appearance": {"console_transcript_style": "role_accents"}},
        )
        await pilot.pause()

    assert saved == []
    assert app.app_config["appearance"]["console_transcript_style"] == "role_accents"
    assert app._console_appearance_refresh_generation == 1
    assert refresh_signals == [1]


@pytest.mark.asyncio
@private_profile_test
async def test_settings_appearance_library_reader_controls_round_trip_all_destinations(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["library"] = {
        "search": {"history": ["keep-me"]},
        "reader": {
            "library_open": False,
            "custom_widths_enabled": True,
            "library_width": 34,
            "future_shared": "keep",
        },
        "media_reader": {
            "items_open": True,
            "items_width": 52,
        },
        "conversations_reader": {"items_open": False, "items_width": 48},
        "notes_reader": {
            "items_open": True,
            "items_width": 56,
            "files_tree_open": False,
            "files_tree_width": 58,
        },
        "prompts_reader": {"items_open": False, "items_width": 60},
        "skills_reader": {
            "items_open": True,
            "items_width": 64,
            "future_skills": "keep",
        },
    }
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)

        assert "Collapsed" in str(
            screen.query_one(
                "#settings-appearance-library-media-library-open", Button
            ).label
        )
        assert "Open" in str(
            screen.query_one(
                "#settings-appearance-library-media-items-open", Button
            ).label
        )
        assert "Custom width" in str(
            screen.query_one(
                "#settings-appearance-library-media-custom-widths", Button
            ).label
        )
        assert (
            screen.query_one(
                "#settings-appearance-library-media-library-width", Input
            ).value
            == "34"
        )
        for destination, expected_open, expected_width in (
            ("media", "Open", "52"),
            ("conversations", "Collapsed", "48"),
            ("notes", "Open", "56"),
            ("prompts", "Collapsed", "60"),
            ("skills", "Open", "64"),
        ):
            assert expected_open in str(
                screen.query_one(
                    f"#settings-appearance-library-{destination}-items-open",
                    Button,
                ).label
            )
            assert (
                screen.query_one(
                    f"#settings-appearance-library-{destination}-items-width",
                    Input,
                ).value
                == expected_width
            )
        labels = {str(widget.renderable) for widget in screen.query(Static)}
        assert "Folder Files tree pane" in labels
        assert "Folder Files tree width" in labels
        assert "Collapsed" in str(
            screen.query_one(
                "#settings-appearance-library-notes-files-tree-open", Button
            ).label
        )
        folder_tree_width = screen.query_one(
            "#settings-appearance-library-notes-files-tree-width", Input
        )
        assert folder_tree_width.value == "58"
        folder_tree_width.value = "73"
        screen.handle_appearance_library_media_layout_width(
            Input.Changed(folder_tree_width, folder_tree_width.value)
        )
        assert "Folder Files tree width" in _visible_text(screen)
        assert screen._category_has_unsaved_changes(SettingsCategoryId.APPEARANCE)

        screen._active_settings_field_id = (
            "settings-appearance-library-media-library-open"
        )
        guide_text = "\n".join(
            f"{label}: {value}"
            for label, value in screen._appearance_field_guidance_rows()
        )
        assert "Shared Library rail" in guide_text
        assert "library.reader" in guide_text
        assert "library.<destination>_reader" in guide_text
        visible = _visible_text(screen)
        assert "Library rail" in visible
        assert "Library pane" not in visible
        search_labels = dict(
            settings_screen_module.FIELD_SEARCH_INDEX[SettingsCategoryId.APPEARANCE]
        )
        assert (
            search_labels["settings-appearance-library-media-library-open"]
            == "Shared Library rail"
        )
        assert "Automatic: 3:13 plus five, bounded to 29–39 cells." in visible
        assert "Custom: preferred 24–48 cells" in visible
        assert "keep 40 content cells" in visible
        assert "Adaptive readers may collapse panes" in visible
        assert "below 64 columns" in visible
        assert "‹ Library" in visible
        assert "< Library" in visible

        screen.query_one("#settings-appearance-library-media-reset").scroll_visible(
            animate=False
        )
        await pilot.pause()
        await pilot.click("#settings-appearance-library-media-reset")
        await pilot.pause()

        assert "Open" in str(
            screen.query_one(
                "#settings-appearance-library-media-library-open", Button
            ).label
        )
        assert "Automatic width" in str(
            screen.query_one(
                "#settings-appearance-library-media-custom-widths", Button
            ).label
        )
        assert screen.query_one(
            "#settings-appearance-library-media-library-width", Input
        ).disabled
        assert screen.query_one(
            "#settings-appearance-library-media-items-width", Input
        ).disabled
        assert (
            screen.query_one(
                "#settings-appearance-library-notes-files-tree-open", Button
            ).label
            == "Open"
        )
        assert (
            screen.query_one(
                "#settings-appearance-library-notes-files-tree-width", Input
            ).value
            == "50"
        )

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Appearance defaults saved.")

    assert saved[-1]["library"] == {
        "search": {"history": ["keep-me"]},
        "reader": {
            "future_shared": "keep",
            "library_open": True,
            "custom_widths_enabled": False,
            "library_width": 36,
        },
        "media_reader": {
            "items_open": True,
            "items_width": 50,
        },
        "collections_reader": {"items_open": True, "items_width": 50},
        "conversations_reader": {"items_open": True, "items_width": 50},
        "notes_reader": {
            "items_open": True,
            "items_width": 50,
            "files_tree_open": True,
            "files_tree_width": 50,
        },
        "prompts_reader": {"items_open": True, "items_width": 50},
        "skills_reader": {
            "future_skills": "keep",
            "items_open": True,
            "items_width": 50,
        },
    }
    assert app._library_reader_layout_refresh_generation == 1


@pytest.mark.asyncio
@private_profile_test
async def test_settings_keeps_dormant_library_width_through_resize_mode_and_generation(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["library"] = {
        "reader": {
            "library_open": True,
            "custom_widths_enabled": False,
            "library_width": 48,
        }
    }
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)
        selector = "#settings-appearance-library-media-library-width"

        field = screen.query_one(selector, Input)
        assert field.value == "48"
        assert field.disabled

        toggle = screen.query_one(
            "#settings-appearance-library-media-custom-widths", Button
        )
        detail = screen.query_one("#settings-detail-pane-body", VerticalScroll)
        detail.scroll_to_widget(toggle, animate=False)
        await pilot.pause()
        assert detail.region.contains_region(toggle.region), (
            detail.region,
            toggle.region,
        )
        click_offset = (toggle.region.width // 2, 0)
        assert await pilot.click(toggle, offset=click_offset)
        await pilot.pause()
        field = screen.query_one(selector, Input)
        assert field.value == "48"
        assert not field.disabled

        await pilot.pause(0.1)
        toggle = screen.query_one(
            "#settings-appearance-library-media-custom-widths", Button
        )
        click_offset = (toggle.region.width // 2, 0)
        assert await pilot.click(toggle, offset=click_offset)
        await pilot.pause()
        field = screen.query_one(selector, Input)
        assert field.value == "48"
        assert field.disabled

        await pilot.resize_terminal(70, 40)
        await pilot.resize_terminal(190, 55)
        app._library_reader_layout_refresh_generation = (
            int(getattr(app, "_library_reader_layout_refresh_generation", 0)) + 1
        )
        screen.refresh(layout=True)
        await pilot.pause()

        await _open_settings_category(pilot, "#settings-category-overview")
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)
        field = screen.query_one(selector, Input)

        assert field.value == "48"
        assert field.disabled

    assert saved == []
    assert app.app_config["library"]["reader"] == {
        "library_open": True,
        "custom_widths_enabled": False,
        "library_width": 48,
    }


@pytest.mark.asyncio
@private_profile_test
async def test_settings_appearance_revert_restores_loaded_values(request):
    app = _build_test_app()
    app.app_config["general"] = {"palette_theme_limit": 1}
    app.app_config["web_server"] = {"font_size": 12}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)
        font_size = screen.query_one("#settings-appearance-font-size", Input)
        expression_mode = screen.query_one(
            "#settings-appearance-character-expression-mode", Select
        )
        expression_mode.value = "static"
        screen.handle_appearance_character_expression_mode_changed(
            Select.Changed(expression_mode, "static")
        )
        assert (
            app.app_config.get("appearance", {}).get(
                "character_expression_mode", "dynamic"
            )
            == "dynamic"
        )
        font_size.value = "16"
        screen.handle_appearance_font_size_changed(
            Input.Changed(font_size, font_size.value)
        )

        assert "Unsaved" in _visible_text(screen)

        screen.action_settings_revert_category()
        await pilot.pause()
        # task-1340: revert of a dirty category asks for confirmation first.
        await pilot.click("#confirm-button")
        await pilot.pause()

        assert font_size.value == "12"
        assert expression_mode.value == "dynamic"
        assert not screen._category_has_unsaved_changes(SettingsCategoryId.APPEARANCE)
        assert "No unsaved changes" in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_appearance_preview_checks_draft_without_theme_or_save(
    request,
    monkeypatch,
):
    """TASK-32948: Preview no longer sets app.theme (the picker's Try does)."""
    app = _build_test_app()
    app.app_config["general"] = {"default_theme": "textual-dark"}
    app.theme = "textual-dark"
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)
        density = screen.query_one("#settings-appearance-density", Select)
        density.value = "compact"
        screen.handle_appearance_density_changed(Select.Changed(density, density.value))

        screen.query_one("#settings-preview-appearance").scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#settings-preview-appearance")
        text = _visible_text(screen)

        assert app.theme == "textual-dark"
        assert saved == []
        assert "Appearance defaults are valid; Save persists them." in text
        assert "Unsaved" in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_appearance_focused_input_keeps_typed_text_visible(request):
    app = _build_test_app()
    app.app_config["general"] = {"palette_theme_limit": 1}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)
        palette_limit = screen.query_one(
            "#settings-appearance-palette-theme-limit", Input
        )
        palette_limit.focus()

        await pilot.press("2")

        assert palette_limit.value.endswith("2")
        assert palette_limit.region.width > 10
        assert screen.app.focused is palette_limit


def test_settings_appearance_save_uses_exclusive_thread_worker():
    worker = SettingsScreen.__dict__["_settings_save_appearance_worker"]
    source = inspect.getsource(SettingsScreen)

    assert getattr(worker, "__wrapped__", None) is not None
    # TASK-19559: the group is now explicit, so this worker cancels only
    # its own predecessor rather than every other exclusive worker on the
    # Settings screen (Textual puts an ungrouped exclusive worker in the
    # shared "default" group).
    assert (
        '@work(exclusive=True, group="settings-save-appearance", thread=True)\n'
        "    def _settings_save_appearance_worker"
    ) in source


def test_settings_storage_defaults_load_validate_and_build_save_payload(tmp_path):
    try:
        from tldw_chatbook.UI.Screens.settings_storage_defaults import (
            SettingsStorageDefaults,
            build_storage_check_rows,
            build_storage_save_sections,
            load_storage_defaults,
            validate_storage_defaults,
        )
    except ModuleNotFoundError as exc:
        pytest.fail(f"Storage defaults helper is missing: {exc}")

    base_dir = tmp_path / "tldw"
    base_dir.mkdir()
    db_dir = base_dir / "db"
    db_dir.mkdir()
    app_config = {
        "database": {
            "USER_DB_BASE_DIR": str(base_dir),
            "chachanotes_db_path": str(db_dir / "chatbook.db"),
            "prompts_db_path": str(db_dir / "prompts.db"),
            "media_db_path": str(db_dir / "media.db"),
            "research_db_path": str(db_dir / "research.db"),
            "writing_db_path": str(db_dir / "writing.db"),
            "library_collections_db_path": str(db_dir / "collections.db"),
            "workspaces_db_path": str(db_dir / "workspaces.db"),
            "check_integrity_on_startup": True,
        }
    }

    defaults = load_storage_defaults(app_config)

    assert defaults.user_db_base_dir == str(base_dir)
    assert defaults.chachanotes_db_path.endswith("chatbook.db")
    assert validate_storage_defaults(defaults).valid is True

    invalid = SettingsStorageDefaults(
        user_db_base_dir="",
        chachanotes_db_path="../outside.db",
        prompts_db_path=str(db_dir / "prompts.db"),
        media_db_path=str(db_dir / "media.db"),
        research_db_path=str(db_dir / "research.db"),
        writing_db_path=str(db_dir / "writing.db"),
        library_collections_db_path=str(db_dir / "collections.db"),
        workspaces_db_path=str(db_dir / "workspaces.db"),
    )
    validation = validate_storage_defaults(invalid)

    assert validation.valid is False
    assert "Base data directory" in validation.message

    edited = SettingsStorageDefaults(
        **{
            **defaults.__dict__,
            "media_db_path": "~/custom/tldw-media.db",
        }
    )
    section_values = build_storage_save_sections(app_config, edited)

    assert section_values["database"]["media_db_path"] == "~/custom/tldw-media.db"
    assert section_values["database"]["check_integrity_on_startup"] is True

    null_byte = SettingsStorageDefaults(
        **{
            **defaults.__dict__,
            "media_db_path": f"{db_dir / 'media'}\x00.db",
        }
    )
    rows = build_storage_check_rows(null_byte)

    assert rows[0] == "Storage check: complete"
    assert "Media DB must be a single filesystem path." in rows
    assert "Storage check blocked: fix invalid paths first." in rows

    windows_traversal = SettingsStorageDefaults(
        **{
            **defaults.__dict__,
            "media_db_path": r"C:\tmp\..\outside.db",
        }
    )

    validation = validate_storage_defaults(windows_traversal)

    assert validation.valid is False
    assert "Media DB cannot contain parent-directory traversal." in validation.message

    existing_directory = db_dir / "media-directory.db"
    existing_directory.mkdir()
    directory_as_database = SettingsStorageDefaults(
        **{
            **defaults.__dict__,
            "media_db_path": str(existing_directory),
        }
    )

    validation = validate_storage_defaults(directory_as_database)

    assert validation.valid is False
    assert (
        "Media DB must be a database file path, not a directory." in validation.message
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_storage_renders_guided_defaults_and_validates(
    request, tmp_path
):
    app = _build_test_app()
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    app.app_config["database"] = {
        "USER_DB_BASE_DIR": str(tmp_path),
        "chachanotes_db_path": str(db_dir / "chatbook.db"),
        "prompts_db_path": str(db_dir / "prompts.db"),
        "media_db_path": str(db_dir / "media.db"),
        "research_db_path": str(db_dir / "research.db"),
        "writing_db_path": str(db_dir / "writing.db"),
        "library_collections_db_path": str(db_dir / "collections.db"),
        "workspaces_db_path": str(db_dir / "workspaces.db"),
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(195, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-storage")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "Storage defaults" in text
        assert "Changes apply on next launch" in text
        assert "no files are moved or reconnected" in text
        assert screen.query_one(
            "#settings-storage-user-db-base-dir", Input
        ).value == str(tmp_path)
        assert screen.query_one(
            "#settings-storage-media-db-path", Input
        ).value.endswith("media.db")
        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert screen.query_one("#settings-revert-category", Button).disabled is True

        media = screen.query_one("#settings-storage-media-db-path", Input)
        media.value = "../outside.db"
        screen.handle_storage_media_db_path_changed(Input.Changed(media, media.value))

        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert "Media DB cannot contain parent-directory traversal." in _visible_text(
            screen
        )
        assert media.has_class("settings-invalid-input")

        media.value = str(db_dir / "media-next.db")
        screen.handle_storage_media_db_path_changed(Input.Changed(media, media.value))

        assert screen.query_one("#settings-save-category", Button).disabled is False
        assert not media.has_class("settings-invalid-input")
        assert "Unsaved" in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_storage_surfaces_check_action_before_long_path_editor(
    request, tmp_path
):
    app = _build_test_app()
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    app.app_config["database"] = {
        "USER_DB_BASE_DIR": str(tmp_path),
        "chachanotes_db_path": str(db_dir / "chatbook.db"),
        "prompts_db_path": str(db_dir / "prompts.db"),
        "media_db_path": str(db_dir / "media.db"),
        "research_db_path": str(db_dir / "research.db"),
        "writing_db_path": str(db_dir / "writing.db"),
        "library_collections_db_path": str(db_dir / "collections.db"),
        "workspaces_db_path": str(db_dir / "workspaces.db"),
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-storage")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert text.index("Draft path check") < text.index("Database paths")

        # TASK-720: configured config values and runtime-resolved files must
        # not read as two conflicting current locations - the inputs are
        # labeled configured, the resolved list is labeled active, and a note
        # explains why they can differ (per-profile resolution).
        assert "Database paths (configured)" in text
        assert "Active files (resolved this session)" in text
        assert "can differ when a user profile is set" in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_storage_save_and_revert_defaults(
    request, monkeypatch, tmp_path
):
    app = _build_test_app()
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    app.app_config["database"] = {
        "USER_DB_BASE_DIR": str(tmp_path),
        "chachanotes_db_path": str(db_dir / "chatbook.db"),
        "prompts_db_path": str(db_dir / "prompts.db"),
        "media_db_path": str(db_dir / "media.db"),
        "research_db_path": str(db_dir / "research.db"),
        "writing_db_path": str(db_dir / "writing.db"),
        "library_collections_db_path": str(db_dir / "collections.db"),
        "workspaces_db_path": str(db_dir / "workspaces.db"),
        "check_integrity_on_startup": True,
    }
    saved = []

    class FakeAdapter(settings_screen_module.SettingsConfigAdapter):
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(195, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-storage")
        screen = _active_destination_screen(host)
        workspaces = screen.query_one("#settings-storage-workspaces-db-path", Input)
        workspaces.value = str(db_dir / "workspaces-next.db")
        screen.handle_storage_workspaces_db_path_changed(
            Input.Changed(workspaces, workspaces.value)
        )

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Storage defaults saved.")

        assert saved
        assert saved[-1]["database"]["workspaces_db_path"].endswith(
            "workspaces-next.db"
        )
        assert app.app_config["database"]["workspaces_db_path"].endswith(
            "workspaces-next.db"
        )
        assert "Restart Chatbook" in _visible_text(screen)

        prompts = screen.query_one("#settings-storage-prompts-db-path", Input)
        prompts.value = str(db_dir / "prompts-next.db")
        screen.handle_storage_prompts_db_path_changed(
            Input.Changed(prompts, prompts.value)
        )

        assert "Unsaved" in _visible_text(screen)

        screen.action_settings_revert_category()
        await pilot.pause()
        # task-1340: revert of a dirty category asks for confirmation first.
        await pilot.click("#confirm-button")
        await pilot.pause()

        assert prompts.value.endswith("prompts.db")
        assert not screen._category_has_unsaved_changes(SettingsCategoryId.STORAGE)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_storage_bound_refusal_says_why_and_what_to_do(
    request, monkeypatch, tmp_path
):
    """TASK-47119: the config owner's refusal reaches Storage as guidance.

    The refusal itself is pinned against real writers in
    Tests/Backup_Recovery/test_config_binding_writes.py; this pins the copy
    and that the worker reads the refusal on the writer's own thread.
    """
    app = _build_test_app()
    folder = tmp_path / "profile[b]"  # shown literally, never as markup
    notices = []

    class RefusingAdapter(settings_screen_module.SettingsConfigAdapter):
        def save_sections(self, section_values):
            # What the config writer records on its thread when it refuses.
            from tldw_chatbook.Backup_Recovery import config_binding

            config_binding._REFUSAL.error = config_module.ConfigStoragePathBoundError(
                (("media_db_path", "outside"),), folder
            )
            return False

    monkeypatch.setattr(
        settings_screen_module, "SettingsConfigAdapter", RefusingAdapter
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(195, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-storage")
        screen = _active_destination_screen(host)
        monkeypatch.setattr(
            screen.app,
            "notify",
            lambda message, **kwargs: notices.append((message, kwargs)),
        )
        media = screen.query_one("#settings-storage-media-db-path", Input)
        media.value = str(tmp_path / "outside.db")
        screen.handle_storage_media_db_path_changed(Input.Changed(media, media.value))

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Not saved:")
        line = screen.query_one("#settings-storage-save-result", Static)
        text = _static_text(line)
        # Rendered literally: with markup on, the folder's "[b]" would vanish.
        assert f"({folder})" in line.visual.plain
        assert text.startswith(
            "Not saved: a backup Replace was started on this profile, or an"
            " isolated restore created it, and that keeps its databases inside"
            " the folders the restore covered. This save would put Media DB outside them."
            " Choose an absolute path in a folder that already exists inside this"
            f" profile's folder ({folder}), or keep the current one, then Save again."
        )
        assert "Failed to save Storage defaults." not in _visible_text(screen)
        assert notices == [(text, {"severity": "error", "markup": False})]
        assert screen._category_has_unsaved_changes(SettingsCategoryId.STORAGE)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_storage_failure_never_shows_an_earlier_refusal(
    request, monkeypatch, tmp_path
):
    """TASK-47119 round 2: a refusal left on the worker's thread is not this save's.

    Worker threads are reused; the worker drops any refusal before it writes,
    so a save that fails for another reason says so.
    """
    app = _build_test_app()
    stale = [
        config_module.ConfigStoragePathBoundError(
            (("media_db_path", "outside"),), tmp_path
        )
    ]
    monkeypatch.setattr(
        settings_screen_module,
        "take_storage_path_refusal",
        lambda: stale.pop() if stale else None,
    )

    class FailingAdapter(settings_screen_module.SettingsConfigAdapter):
        def save_sections(self, section_values):
            return False

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FailingAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(195, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-storage")
        screen = _active_destination_screen(host)
        media = screen.query_one("#settings-storage-media-db-path", Input)
        media.value = str(tmp_path / "media-next.db")
        screen.handle_storage_media_db_path_changed(Input.Changed(media, media.value))

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Failed to save Storage defaults.")
        assert "Not saved:" not in _visible_text(screen)


def test_settings_storage_save_uses_exclusive_thread_worker():
    worker = SettingsScreen.__dict__["_settings_save_storage_worker"]
    source = inspect.getsource(SettingsScreen)

    assert getattr(worker, "__wrapped__", None) is not None
    # TASK-19559: the group is now explicit, so this worker cancels only
    # its own predecessor rather than every other exclusive worker on the
    # Settings screen (Textual puts an ungrouped exclusive worker in the
    # shared "default" group).
    assert (
        '@work(exclusive=True, group="settings-save-storage", thread=True)\n'
        "    def _settings_save_storage_worker"
    ) in source


@pytest.mark.asyncio
@private_profile_test
async def test_settings_library_rag_save_does_not_touch_app_config_and_persists_profile(
    request, monkeypatch, tmp_path
):
    """Regression guard for the dead-writes bug this task retires.

    app_config may be Mapping-like (UserDict) elsewhere in Settings; the RAG
    category must not choke on that. And since RAG saves now go through the
    active-profile adapter, save must never mutate app_config -- it persists
    to the active profile's file instead.
    """
    mgr, profile, _state = _wire_rag_profile_adapter(monkeypatch, tmp_path)

    app = _build_test_app()
    app.app_config = UserDict(
        {
            "AppRAGSearchConfig": {
                "rag": {
                    "search": {"default_top_k": 10},
                    "retriever": {},
                }
            }
        }
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.LIBRARY_RAG,
            selector="#settings-library-rag-default-top-k",
        )
        top_k = screen.query_one("#settings-library-rag-default-top-k", Input)
        top_k.value = "12"
        screen.handle_library_rag_default_top_k_changed(
            Input.Changed(top_k, top_k.value)
        )

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Library/RAG defaults saved.")

    assert isinstance(app.app_config, UserDict)
    # Untouched: the RAG category no longer writes AppRAGSearchConfig.* keys.
    assert app.app_config["AppRAGSearchConfig"]["rag"]["search"]["default_top_k"] == 10

    from tldw_chatbook.RAG_Search.config_profiles import ConfigProfileManager

    mgr2 = ConfigProfileManager(profiles_dir=mgr.profiles_dir)
    assert mgr2.get_profile(profile.id).rag_config.search.default_top_k == 12


@pytest.mark.asyncio
@private_profile_test
async def test_settings_domain_category_renders_read_only_owner_contract(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-category-search")
        await pilot.press("/")
        await _wait_for_settings_search_focus(screen, pilot)
        await pilot.press(*"acp")
        await _wait_for_settings_text(screen, pilot, "Filter: acp")
        await pilot.press("enter")
        await _wait_for_settings_text(screen, pilot, "ACP Defaults")
        text = _visible_text(screen)

        assert "ACP Defaults" in text
        assert "Owner destination: ACP" in text
        assert "ACP owns runtime launch" in text


def test_settings_server_sync_workspace_rows_use_source_contracts():
    captured_sync_kwargs = {}

    class FakeSyncScopeService:
        def list_write_sync_promotion_states(self, **kwargs):
            captured_sync_kwargs.update(kwargs)
            return (
                SyncPromotionState(
                    domain="library_collections",
                    surface_label="Collections",
                    status="dry-run",
                    authority_label="Authority: local-first",
                    sync_label="Sync: dry-run only",
                    review_label="Review: required before writes",
                    conflict_label="Conflicts: none reported",
                    rollback_label="Rollback: not required",
                    mirror_label="Mirror: no dry-run report yet",
                    primary_recovery="Review dry-run results before enabling writes.",
                ),
            )

    class FakeWorkspaceRegistry:
        def get_active_workspace(self):
            return WorkspaceRecord(
                workspace_id="research",
                name="Research",
                authority=WorkspaceAuthority.SERVER_BACKED,
                sync_status=WorkspaceSyncStatus.READY,
                active=True,
            )

    app = SimpleNamespace(
        app_config={},
        runtime_policy=SimpleNamespace(
            state=RuntimeSourceState(
                active_source="server",
                active_server_id="server-main",
                server_configured=True,
                last_known_server_label="Main Server",
            )
        ),
        server_context_provider=SimpleNamespace(
            get_active_context=lambda: SimpleNamespace(
                auth_token="settings-scope-token",
                credential_source="test",
            )
        ),
        sync_scope_service=FakeSyncScopeService(),
        workspace_registry_service=FakeWorkspaceRegistry(),
        console_chat_store=SimpleNamespace(
            workspace_context=SimpleNamespace(active_workspace_id="research")
        ),
        get_acp_runtime_session_state=lambda: ACPRuntimeSessionState(
            runtime_id="local-acp",
            runtime_label="Local ACP",
        ),
    )
    screen = SettingsScreen(app)

    rows = dict(screen._server_sync_workspace_handoff_rows())

    assert captured_sync_kwargs["server_profile_id"] == "server-main"
    assert captured_sync_kwargs["authenticated_principal_id"].startswith(
        "credential-fingerprint:test:"
    )
    assert captured_sync_kwargs["workspace_scope"] == "research"
    assert rows["Active server profile"] == "Main Server (server-main)"
    assert rows["Local/server authority"] == "server; Settings is read-only"
    assert rows["Sync safety"] == "Collections: dry-run only"
    assert rows["Sync recovery"] == "Review dry-run results before enabling writes."
    assert rows["Workspace default"] == (
        "Research (research); authority server-backed; sync ready"
    )
    assert rows["Library visibility"] == LIBRARY_WORKSPACE_VISIBILITY_COPY
    assert rows["Handoff policy"] == (
        "copy/reference/metadata-only by source policy; Console staging is limited to the active workspace"
    )
    assert rows["ACP handoff readiness"] == (
        "ACP runtime configured: Local ACP; no session payload"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_detail_uses_cached_server_sync_rows(
    request, monkeypatch
):
    def fail_if_render_blocks_on_source_contracts(*_args, **_kwargs):
        raise AssertionError("Overview render must use cached source-contract rows")

    monkeypatch.setattr(
        SettingsScreen,
        "_refresh_sync_rows",
        lambda _self: None,
        raising=False,
    )
    monkeypatch.setattr(
        SettingsScreen,
        "_server_sync_workspace_handoff_rows",
        fail_if_render_blocks_on_source_contracts,
    )

    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        # The combined sync-rows refresh (task-290) is patched to a no-op
        # above; settle anyway so _visible_text cannot race any other
        # worker's landing.
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "Server connection: Loading Settings details" in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_reselect_refreshes_cached_source_rows(
    request, monkeypatch
):
    refresh_calls = 0

    def fake_refresh(self):
        nonlocal refresh_calls
        refresh_calls += 1

    monkeypatch.setattr(SettingsScreen, "_refresh_sync_rows", fake_refresh)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        await _open_settings_category(pilot, "#settings-category-overview")

        assert refresh_calls >= 2


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_settings_screen_resume_refreshes_cached_source_rows(monkeypatch):
    refresh_calls = 0

    def fake_refresh(self):
        nonlocal refresh_calls
        refresh_calls += 1

    monkeypatch.setattr(SettingsScreen, "_refresh_sync_rows", fake_refresh)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)):
        screen = _active_destination_screen(host)
        screen.on_screen_resume()

        assert refresh_calls >= 2


def test_settings_server_sync_workspace_rows_fallback_to_read_only_wip_copy():
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    rows = dict(screen._server_sync_workspace_handoff_rows())

    assert rows["Active server profile"] == "local-only; no active server profile"
    assert rows["Local/server authority"] == "local; Settings is read-only"
    assert "Collections: dry-run only" in rows["Sync safety"]
    assert "Workspaces: dry-run only" in rows["Sync safety"]
    assert rows["Workspace default"] == (
        "Local Default; switch in Console (Alt+W), manage in Settings > Workspaces"
    )
    assert rows["Library visibility"] == LIBRARY_WORKSPACE_VISIBILITY_COPY
    assert rows["ACP handoff readiness"] == (
        "ACP runtime not configured; configure runtime and sessions in ACP"
    )


def test_settings_manual_sync_rows_use_preview_service():
    captured_kwargs = {}

    class FakeManualSyncControl:
        def preview(self, **kwargs):
            captured_kwargs.update(kwargs)
            return ManualSyncPreview(
                status="ready",
                can_run=True,
                pending_total=3,
                pending_by_domain={"notes": 2, "chat": 1},
                user_message="Manual Sync preview: 3 pending outgoing changes.",
            )

    app = SimpleNamespace(
        app_config={},
        runtime_policy=SimpleNamespace(
            state=RuntimeSourceState(
                active_source="server",
                active_server_id="server-main",
                server_configured=True,
            )
        ),
        server_context_provider=SimpleNamespace(
            get_active_context=lambda: SimpleNamespace(
                auth_token="settings-sync-token",
                credential_source="test",
            )
        ),
        manual_sync_control_service=FakeManualSyncControl(),
    )
    screen = SettingsScreen(app)

    rows = dict(screen._manual_sync_rows())

    assert captured_kwargs["server_profile_id"] == "server-main"
    assert captured_kwargs["authenticated_principal_id"].startswith(
        "credential-fingerprint:test:"
    )
    assert rows["Manual sync status"] == "ready"
    assert (
        rows["Manual sync preview"]
        == "Manual Sync preview: 3 pending outgoing changes."
    )
    assert rows["Pending outgoing"] == "notes: 2; chat: 1"


@private_profile_test
@pytest.mark.asyncio
async def test_settings_enables_only_notes_and_binds_each_run_to_the_reviewed_home(request):
    from types import SimpleNamespace

    enabled = []
    runs = []
    source = {"server_profile_id": "notes-home", "authenticated_principal_id": "owner-a",
              "workspace_scope": "default"}
    target = ("source-file", 1)

    class NotesControl:
        def preview(self, **scope):
            selected = scope == source and scope in enabled
            return SimpleNamespace(
                status="ready" if selected else "preview-only", can_run=selected,
                can_enable_notes=not selected, notes_enabled=selected,
                can_prepare_notes_organization=False, notes_target=target,
                pending_by_domain={"notes.note": 2}, pending_total=2,
                user_message="2 Database Notes ready for the first link.",
            )

        async def enable_notes(self, *, expected_notes_target, **scope):
            assert expected_notes_target == target
            enabled.append(scope)
            return self.preview(**scope)

        async def run_once(self, *, require_database_notes, expected_notes_target, **scope):
            assert require_database_notes and expected_notes_target == target
            runs.append(scope)
            return ManualSyncRunResult("success", "Notes are up to date.", {}, self.preview(**scope))

    app = _build_test_app()
    app.manual_sync_control_service = NotesControl()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        screen._active_sync_scope = lambda *args: source.copy()
        screen._refresh_manual_sync_rows()
        await _settle_settings_mount_storm(pilot)
        async def click(button_id):
            button = screen.query_one(button_id, Button)
            button.scroll_visible(animate=False)
            await pilot.pause()
            assert await pilot.click(button_id)
            await pilot.pause()

        await click("#settings-manual-sync-enable-notes")
        assert isinstance(host.screen, ConfirmationDialog)
        assert "notes-home" in host.screen.message and not enabled and not runs
        await pilot.click("#confirm-button")
        await pilot.pause()
        assert enabled == [source] and not runs
        assert not screen.query_one("#settings-manual-sync-enable-notes", Button).display
        await click("#settings-manual-sync-run")
        assert isinstance(host.screen, ConfirmationDialog)
        assert "Database Notes" in host.screen.message and "Chat" not in host.screen.message
        source["authenticated_principal_id"] = "owner-b"
        await pilot.click("#confirm-button")
        await pilot.pause()
        assert not runs
        assert "changed" in dict(screen.manual_sync_rows)["Manual sync result"].lower()
        source["authenticated_principal_id"] = "owner-a"
        screen._refresh_manual_sync_rows()
        await _settle_settings_mount_storm(pilot)
        await click("#settings-manual-sync-run")
        await pilot.click("#confirm-button")
        await pilot.pause()
        assert runs == [source]
        assert not screen.query_one("#settings-manual-sync-run", Button).disabled


@private_profile_test
@pytest.mark.asyncio
async def test_settings_selects_chat_independently_and_checks_the_confirmed_account(request):
    from dataclasses import replace

    scope = dict(server_profile_id="personal-home", authenticated_principal_id="alice", workspace_scope=None)
    preview = ManualSyncPreview("preview-only", False, 0, {}, "Database Notes is available.",
                                can_enable_notes=True, can_enable_chat=True, chat_target=("chat-owner",))
    calls = []

    class Control:
        def preview(self, **kwargs):
            return preview

        async def enable_chat(self, *, expected_chat_target, **kwargs):
            nonlocal preview
            assert expected_chat_target == preview.chat_target
            calls.append(("enable", kwargs))
            preview = replace(preview, can_enable_chat=False, chat_enabled=True)
            return preview

        async def run_chat(self, *, expected_chat_target, **kwargs):
            assert expected_chat_target == preview.chat_target
            calls.append(("run", kwargs))
            return ManualSyncRunResult("success", "Chat is up to date.", {}, preview)

    app = _build_test_app()
    app.manual_sync_control_service = Control()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        screen._active_sync_scope = lambda *args: scope.copy()

        async def open_chat():
            screen._refresh_manual_sync_rows()
            await _settle_settings_mount_storm(pilot)
            await _click_scrolled_settings_button(screen, pilot, "#settings-manual-sync-chat")
            await pilot.pause()
            assert isinstance(host.screen, ConfirmationDialog)
            assert "personal-home" in host.screen.message and "Chat" in host.screen.message

        async def confirm():
            assert await pilot.click("#confirm-button")
            await host.workers.wait_for_complete()
            await pilot.pause()

        await open_chat()
        await confirm()
        assert calls == [("enable", scope.copy())]
        assert dict(screen.manual_sync_rows)["Database Notes sync"] == "Available to enable"
        assert str(screen.query_one("#settings-manual-sync-chat", Button).label) == "Sync Chat now"
        await open_chat()
        scope["authenticated_principal_id"] = "bob"
        await confirm()
        assert len(calls) == 1
        assert "changed" in dict(screen.manual_sync_rows)["Manual sync result"].lower()
        scope["authenticated_principal_id"] = "alice"
        await open_chat()
        await confirm()
        assert calls[-1] == ("run", scope)


@private_profile_test
@pytest.mark.asyncio
async def test_settings_independently_selects_chat_files_and_media_originals(request):
    from dataclasses import replace

    from Tests.UI.library_quit_guard_support import _until

    scope = dict(server_profile_id="file-home", authenticated_principal_id="alice", workspace_scope=None)
    preview = ManualSyncPreview("preview-only", False, 0, {}, "Choose a library.",
        chat_enabled=True, chat_target=("chat",), can_enable_chat_attachments=True,
        media_target=("media",), can_enable_media=True)
    calls = []

    class Control:
        def preview(self, **kwargs):
            return preview

        async def enable_chat(self, *, expected_chat_target, include_attachments, **kwargs):
            nonlocal preview
            assert include_attachments and expected_chat_target == ("chat",)
            calls.append(("attachments", kwargs))
            preview = replace(preview, can_enable_chat_attachments=False, chat_attachments_enabled=True)
            return preview

        async def enable_media(self, *, expected_media_target, **kwargs):
            nonlocal preview
            assert expected_media_target == ("media",)
            calls.append(("enable media", kwargs))
            preview = replace(preview, can_enable_media=False, media_enabled=True)
            return preview

        async def run_media(self, *, expected_media_target, **kwargs):
            assert expected_media_target == ("media",)
            calls.append(("transfer", kwargs))
            return ManualSyncRunResult("success", "Media files are up to date.", {}, preview)

    app = _build_test_app()
    app.manual_sync_control_service = Control()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(160, 50)) as pilot:
        screen = _active_destination_screen(host)
        screen._active_sync_scope = lambda *args: scope.copy()
        screen._refresh_manual_sync_rows()
        await _settle_settings_mount_storm(pilot)
        for selector, choice in (
            ("#settings-automatic-chat", "Cancel"),
            ("#settings-manual-sync-attachments", "Cancel"),
            ("#settings-manual-sync-attachments", "Include Chat attachments"),
            ("#settings-automatic-chat", "Cancel"),
            ("#settings-manual-sync-media", "Enable Media file sync"),
            ("#settings-manual-sync-media", "Sync Media files now"),
        ):
            await _click_scrolled_settings_button(screen, pilot, selector)
            target = "#cancel-button" if choice == "Cancel" else "#confirm-button"
            await _until(
                pilot,
                lambda target=target: (
                    isinstance(host.screen, ConfirmationDialog)
                    and host.screen.query(target)
                    and host.screen.query_one(target).region.area > 0
                ),
                f"painted {selector} confirmation",
            )
            assert "file-home" in host.screen.message
            if selector == "#settings-automatic-chat":
                assert "Undo" in host.screen.message
                assert (
                    "attached files" in host.screen.message
                ) == preview.chat_attachments_enabled
            if choice != "Cancel":
                assert str(host.screen.query_one(target, Button).label) == choice
            assert await pilot.click(target), (selector, choice)
            await _until(pilot, lambda: host.screen is screen, "return to Settings")
            await _settle_settings_mount_storm(pilot)
            assert dict(screen.manual_sync_rows)["Automatic Chat sync"] == "Off"
        assert calls == [(name, scope) for name in ("attachments", "enable media", "transfer")]
        assert dict(screen.manual_sync_rows)["Chat attachments"] == "Included"


def test_settings_manual_sync_rows_block_without_control_service():
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    rows = dict(screen._manual_sync_rows())

    assert rows["Manual sync status"] == "blocked"
    assert rows["Manual sync preview"] == "Manual Sync control is not available."


@private_profile_test
@pytest.mark.asyncio
async def test_settings_legacy_and_organization_confirmations_keep_their_enrollment(request):
    from dataclasses import replace

    scope = {"server_profile_id": "home", "authenticated_principal_id": "one", "workspace_scope": None}
    legacy = ManualSyncPreview(
        "ready", True, 1, {"chat": 1}, "One outgoing Chat change.",
        profile={"dataset_id": "old-library", "device_id": "one-device", "updated_at": "enrolled"},
    )
    selected = legacy
    runs = []

    class Control:
        def preview(self, **kwargs):
            return selected

        async def run_once(self, **kwargs):
            runs.append(kwargs)
            return ManualSyncRunResult("success", "Prepared.", {}, selected)

    app = _build_test_app()
    app.manual_sync_control_service = Control()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        screen._active_sync_scope = lambda *args: scope.copy()

        async def open_confirmation(button_id):
            screen._refresh_manual_sync_rows()
            await _settle_settings_mount_storm(pilot)
            button = screen.query_one(button_id, Button)
            button.scroll_visible(animate=False)
            await pilot.pause()
            assert await pilot.click(button_id)
            await pilot.pause()
            assert isinstance(host.screen, ConfirmationDialog)

        await open_confirmation("#settings-manual-sync-run")
        scope["authenticated_principal_id"] = "two"
        selected = replace(legacy, notes_enabled=True, notes_target=("other owner",))
        await pilot.click("#confirm-button")
        await pilot.app.workers.wait_for_complete()
        assert not runs

        selected = replace(selected, can_prepare_notes_organization=True)
        await open_confirmation("#settings-manual-sync-prepare-organization")
        selected = replace(selected, profile={**selected.profile, "dataset_id": "replacement"})
        await pilot.click("#confirm-button")
        await pilot.app.workers.wait_for_complete()
        assert not runs

        await open_confirmation("#settings-manual-sync-prepare-organization")
        await pilot.click("#confirm-button")
        await pilot.app.workers.wait_for_complete()
        assert len(runs) == 1 and runs[0]["prepare_notes_organization_only"]
        assert runs[0]["authenticated_principal_id"] == "two"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_manual_sync_run_requires_confirmation_with_pending_counts(
    request,
):
    """task-1367: Run manual sync pushes pending Notes/Chat to a server, so
    it must ask first (seeded with the preview's pending counts) and only
    run the sync on confirm."""
    run_calls = []

    class FakeManualSyncControl:
        def preview(self, **kwargs):
            return ManualSyncPreview(
                status="ready",
                can_run=True,
                pending_total=3,
                pending_by_domain={"notes": 2, "chat": 1},
                user_message="Manual Sync preview: 3 pending outgoing changes.",
            )

        async def run_once(self, **kwargs):
            run_calls.append(kwargs)
            return ManualSyncRunResult(
                status="ok",
                user_message="Manual Sync completed.",
                summary={},
                preview=self.preview(),
            )

    app = _build_test_app()
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="server",
            active_server_id="server-main",
            server_configured=True,
        ),
    )
    app.manual_sync_control_service = FakeManualSyncControl()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        # The mount-time refresh loaded the fake preview into the rows.
        assert dict(screen.manual_sync_rows)["Pending outgoing"] == "notes: 2; chat: 1"

        await _click_scrolled_settings_button(
            screen, pilot, "#settings-manual-sync-run"
        )
        await _settle_settings_mount_storm(pilot)

        # Confirmation dialog is up, seeded with the pending counts, and
        # NOTHING was pushed to the server yet.
        dialog = host.screen
        assert isinstance(dialog, ConfirmationDialog)
        assert "notes: 2" in dialog.message
        assert "chat: 1" in dialog.message
        assert run_calls == []
        assert dict(screen.manual_sync_rows)["Manual sync status"] == "ready"

        # Cancel keeps everything untouched.
        await pilot.click("#cancel-button")
        await pilot.pause()
        assert not isinstance(host.screen, ConfirmationDialog)
        assert run_calls == []

        # Re-invoke and confirm: only now does the sync run.
        await _click_scrolled_settings_button(
            screen, pilot, "#settings-manual-sync-run"
        )
        await _settle_settings_mount_storm(pilot)
        assert isinstance(host.screen, ConfirmationDialog)
        await pilot.click("#confirm-button")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert len(run_calls) == 1
        assert run_calls[0]["server_profile_id"] == "server-main"
        # Note: no final-row assertion -- popping the dialog resumes the
        # screen and queues a fresh preview refresh (on_screen_resume), so
        # the visible rows may show either the run result or the refresh.


def test_settings_apply_manual_sync_result_updates_rows():
    preview = ManualSyncPreview(
        status="ready",
        can_run=True,
        pending_total=1,
        pending_by_domain={"chat": 1},
        user_message="Manual Sync preview: 1 pending outgoing change.",
    )
    result = ManualSyncRunResult(
        status="partial-failure",
        user_message="Manual Sync partially completed.",
        summary={"outbox_retained": 1},
        preview=preview,
    )
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    screen._apply_manual_sync_result(result)

    rows = dict(screen.manual_sync_rows)
    assert rows["Manual sync status"] == "partial-failure"
    assert rows["Manual sync result"] == "Manual Sync partially completed."


@pytest.mark.asyncio
async def test_settings_adoption_review_keeps_its_account_and_dataset():
    scope = {"server_profile_id": "home", "authenticated_principal_id": "one", "workspace_scope": None}
    profile = {**scope, "profile_mode": "local_first_sync", "dataset_id": "one-dataset",
               "device_id": "one-device", "updated_at": "enrolled"}
    preview = ManualSyncPreview("setup", False, 0, {}, "Organization setup.", profile=profile)
    control = SimpleNamespace(preview=lambda **kwargs: preview, resolve_notes_organization_adoption=Mock(return_value=True))
    screen = SettingsScreen(SimpleNamespace(app_config={}, manual_sync_control_service=control))
    screen._active_sync_scope = lambda *args: scope.copy()
    screen._manual_sync_run_worker = Mock()
    review = SyncV2ConflictReviewItem(
        "notes.folder", "Folder", "A folder needs review.", "", "",
        {"merge": "available", "rename_local": "available", "keep_local": "available"}, "review",
    )
    screen._apply_manual_sync_result(ManualSyncRunResult("conflict", "Review required.", {}, preview, (review,)))
    scope["authenticated_principal_id"] = "two"
    await screen._resolve_notes_adoption("merge", "review", None)
    control.resolve_notes_organization_adoption.assert_not_called()
    screen._manual_sync_run_worker.assert_not_called()


def test_settings_apply_manual_sync_result_includes_conflict_review_summary():
    preview = ManualSyncPreview(
        status="ready",
        can_run=True,
        pending_total=1,
        pending_by_domain={"notes": 1},
        user_message="Manual Sync preview: 1 pending outgoing change.",
    )
    result = ManualSyncRunResult(
        status="conflict",
        user_message="Manual Sync found 1 conflict.",
        summary={"outbox_retained": 1},
        preview=preview,
        conflict_reviews=(
            SyncV2ConflictReviewItem(
                domain="notes",
                item_label="Research note",
                cause="Remote edit conflicts with local edit.",
                local_summary="Local title changed.",
                remote_summary="Remote body changed.",
                recovery_options={
                    "retry": "available",
                    "keep-local": "available",
                    "accept-remote": "available",
                    "duplicate-fork": "available",
                    "defer-later": "available",
                },
            ),
        ),
    )
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    screen._apply_manual_sync_result(result)

    rows = dict(screen.manual_sync_rows)
    assert rows["Conflict review"] == (
        "notes | Research note | Remote edit conflicts with local edit. | "
        "local: Local title changed. | remote: Remote body changed."
    )
    assert rows["Recovery options"] == (
        "retry: available; keep-local: available; accept-remote: available; "
        "duplicate-fork: available; defer-later: available"
    )


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("button_id", "action", "new_name"),
    (
        ("#settings-notes-adoption-merge", "merge", None),
        ("#settings-notes-adoption-rename-local", "rename_local", "Local renamed"),
        ("#settings-notes-adoption-keep-local", "keep_local", None),
    ),
)
async def test_settings_notes_adoption_controls_resolve_and_resume_enrollment(
    button_id, action, new_name
):
    resolve_calls = []
    run_calls = []

    class FakeManualSyncControl:
        def preview(self, **kwargs):
            return ManualSyncPreview(
                status="ready",
                can_run=True,
                pending_total=0,
                pending_by_domain={},
                user_message="Manual Sync is ready.",
            )

        def resolve_notes_organization_adoption(self, **kwargs):
            resolve_calls.append(kwargs)
            return True

        async def run_once(self, **kwargs):
            run_calls.append(kwargs)
            return ManualSyncRunResult(
                status="success",
                user_message="Enrollment resumed.",
                summary={},
                preview=self.preview(),
            )

    app = _build_test_app()
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="server",
            active_server_id="server-main",
            server_configured=True,
        ),
    )
    app.manual_sync_control_service = FakeManualSyncControl()
    host = DestinationHarness(app, "settings")
    review = SyncV2ConflictReviewItem(
        conflict_review_id="review-1",
        domain="notes.keyword",
        item_label="Agent lesson",
        cause="A local organization item collides with a server identity.",
        local_summary="Local organization item requires a decision.",
        remote_summary="Server identity remains separate until review.",
        recovery_options={
            "merge": "available",
            "rename_local": "available",
            "keep_local": "available",
        },
    )
    result = ManualSyncRunResult(
        status="conflict",
        user_message="Adoption review required.",
        summary={},
        preview=FakeManualSyncControl().preview(),
        conflict_reviews=(review,),
    )

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen._apply_manual_sync_result(result)
        await pilot.pause()
        assert (
            screen.query_one("#settings-overview-sync-details", Collapsible).collapsed
            is False
        )
        assert "private body" not in _visible_text(screen)
        if new_name is not None:
            name_input = screen.query_one("#settings-notes-adoption-new-name", Input)
            name_input.scroll_visible()
            await pilot.pause()
            name_input.focus()
            await pilot.press(*new_name)
        action_button = screen.query_one(button_id, Button)
        action_button.scroll_visible()
        await pilot.pause()
        action_button.focus()
        await pilot.press("enter")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

    assert len(resolve_calls) == 1
    assert resolve_calls[0]["review_id"] == "review-1"
    assert resolve_calls[0]["action"] == action
    assert resolve_calls[0]["new_name"] == new_name
    assert len(run_calls) == 1


@pytest.mark.asyncio
@private_profile_test
async def test_settings_mixed_conflicts_display_and_resolve_same_adoption_review(
    request,
):
    resolve_calls = []

    class FakeManualSyncControl:
        def preview(self, **kwargs):
            return ManualSyncPreview(
                status="ready",
                can_run=True,
                pending_total=0,
                pending_by_domain={},
                user_message="Manual Sync is ready.",
            )

        def resolve_notes_organization_adoption(self, **kwargs):
            resolve_calls.append(kwargs)
            return True

        async def run_once(self, **kwargs):
            return ManualSyncRunResult(
                status="success",
                user_message="Enrollment resumed.",
                summary={},
                preview=self.preview(),
            )

    app = _build_test_app()
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="server",
            active_server_id="server-main",
            server_configured=True,
        ),
    )
    app.manual_sync_control_service = FakeManualSyncControl()
    host = DestinationHarness(app, "settings")
    generic = SyncV2ConflictReviewItem(
        conflict_review_id="generic-review",
        domain="chat.message",
        item_label="Generic message conflict",
        cause="A generic conflict happened first.",
        local_summary="Generic local summary.",
        remote_summary="Generic remote summary.",
        recovery_options={"retry": "available"},
    )
    adoption = SyncV2ConflictReviewItem(
        conflict_review_id="adoption-review",
        domain="notes.folder",
        item_label="Agent_Lessons",
        cause="The local folder collides with the server identity.",
        local_summary="Local folder is named Agent_Lessons.",
        remote_summary="Server folder is named Agent_Lessons.",
        recovery_options={
            "merge": "available",
            "rename_local": "available",
            "keep_local": "available",
        },
    )
    result = ManualSyncRunResult(
        status="conflict",
        user_message="Review required.",
        summary={},
        preview=FakeManualSyncControl().preview(),
        conflict_reviews=(generic, adoption),
    )

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen._apply_manual_sync_result(result)
        await pilot.pause()
        rows = dict(screen.manual_sync_rows)
        assert "notes.folder | Agent_Lessons" in rows["Conflict review"]
        assert "Local folder is named Agent_Lessons." in rows["Conflict review"]
        assert "Server folder is named Agent_Lessons." in rows["Conflict review"]
        assert "generic" not in rows["Conflict review"].lower()
        button = screen.query_one("#settings-notes-adoption-keep-local", Button)
        button.scroll_visible()
        await pilot.pause()
        button.focus()
        await pilot.press("enter")
        await pilot.app.workers.wait_for_complete()

    assert len(resolve_calls) == 1
    assert resolve_calls[0]["review_id"] == "adoption-review"
    assert resolve_calls[0]["action"] == "keep_local"


def test_settings_manual_sync_run_worker_uses_main_event_loop_async_worker():
    worker = SettingsScreen.__dict__["_manual_sync_run_worker"]
    wrapped = getattr(worker, "__wrapped__", worker)

    assert inspect.iscoroutinefunction(wrapped)


def test_settings_model_discovery_button_handlers_dispatch_workers():
    assert not inspect.iscoroutinefunction(
        SettingsScreen.__dict__["handle_discover_provider_models"]
    )
    assert not inspect.iscoroutinefunction(
        SettingsScreen.__dict__["handle_save_discovered_provider_models"]
    )
    assert not inspect.iscoroutinefunction(
        SettingsScreen.__dict__["handle_clear_discovered_provider_models"]
    )

    for worker_name in (
        "_discover_provider_models_worker",
        "_save_selected_discovered_provider_models_worker",
        "_clear_discovered_provider_models_worker",
    ):
        worker = SettingsScreen.__dict__[worker_name]
        wrapped = getattr(worker, "__wrapped__", worker)
        assert inspect.iscoroutinefunction(wrapped)


def test_settings_status_language_agrees_with_home_console_and_library_contracts():
    app = SimpleNamespace(
        app_config={},
        runtime_policy=SimpleNamespace(
            state=RuntimeSourceState(
                active_source="server",
                active_server_id="server-main",
                server_configured=True,
                last_known_server_label="Main Server",
            )
        ),
        console_chat_store=SimpleNamespace(
            workspace_context=ConsoleWorkspaceContext(active_workspace_id="workspace-a")
        ),
    )
    screen = SettingsScreen(app)

    rows = dict(screen._server_sync_workspace_handoff_rows())
    library_scope = library_screen_module._active_library_sync_scope(app)
    home = summarize_home_dashboard(
        HomeDashboardInput(
            runtime_source="server",
            active_server_id="server-main",
            server_configured=True,
            server_reachability="reachable",
            server_auth_state="authenticated",
        )
    )

    assert rows["Local/server authority"].startswith("server")
    assert library_scope["source_authority"] == "server"
    assert "Mode: Server" in home.sections[0].lines[0]
    assert "Server: Ready" in home.sections[0].lines[0]
    assert rows["Workspace default"] == (
        "workspace-a; Console context active; Library browse/search remains global"
    )
    assert rows["Library visibility"] == LIBRARY_WORKSPACE_VISIBILITY_COPY


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_renders_server_sync_workspace_contracts_in_diagnostics(
    request,
):
    class FakeWorkspaceRegistry:
        def get_active_workspace(self):
            return WorkspaceRecord(
                workspace_id="research",
                name="Research",
                authority=WorkspaceAuthority.LOCAL_ONLY,
                sync_status=WorkspaceSyncStatus.NOT_CONFIGURED,
                active=True,
            )

    app = _build_test_app()
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="server",
            active_server_id="server-main",
            server_configured=True,
            last_known_server_label="Main Server",
        ),
    )
    app.workspace_registry_service = FakeWorkspaceRegistry()
    app.acp_runtime_session_state = ACPRuntimeSessionState(
        runtime_id="local-acp",
        runtime_label="Local ACP",
        session_id="session-1",
        session_title="Ticket triage",
        session_status="running",
        session_payload={"id": "session-1"},
    )

    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_settings_text(screen, pilot, "Server connection: Main Server")
        text = _visible_text(screen)

        assert "Advanced / Diagnostics" in text
        assert "Server connection: Main Server (server-main)" in text
        assert "Active source: server; Settings is read-only" in text
        assert "Collections: dry-run only" in text
        assert "Workspaces: dry-run only" in text
        assert "Research (research); authority local-only; sync not-configured" in text
        assert LIBRARY_WORKSPACE_VISIBILITY_COPY in text
        assert "Conversation updates: copy/reference/" in text
        assert "Console staging is limited to the active workspace" in text
        assert "ACP session ready: Ticket triage (running)" in text
        assert "handoff" not in text.lower()


@pytest.mark.asyncio
@private_profile_test
def test_settings_ownership_record_falls_back_without_crashing(request):
    app = _build_test_app()
    screen = SettingsScreen(app)
    screen._ownership_by_category_cache = {}

    record = screen._ownership_record(SettingsCategoryId.OVERVIEW)

    assert record.category is SettingsCategoryId.OVERVIEW
    assert not record.writes_allowed
    assert "Ownership record missing" in record.read_only_reason


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_renders_ownership_contract_boundaries(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "Settings: edits saved defaults; changes apply after you save" in text
        assert "Console: live chat and run controls stay on the Console screen" in text
        # TASK-35647, rewritten on purpose: the MCP screen is retired.
        assert "MCP: tool servers are managed in Settings ▸ Tools & MCP" in text
        assert "MCP screen" not in text
        assert "ACP: agent runtime and sessions are managed on the ACP screen" in text
        assert "Sync & workspaces: status shown here is read-only" in text
        # task-181: internal architecture/ownership phrasing must not leak.
        assert "Settings owns persisted defaults and validation" not in text
        assert "MCP boundary" not in text
        assert "until source contracts exist" not in text


def test_settings_copy_names_the_rail_category_and_the_real_control():
    """TASK-33002.6: no Settings copy names a category or control that is not there."""
    source = Path(settings_screen_module.__file__).read_text(encoding="utf-8")
    rail = dict(settings_screen_module.ADVANCED_CONFIG_GUIDED_PATHS)[
        SettingsCategoryId.CONSOLE_BEHAVIOR
    ]
    guidance = dict(
        settings_screen_module._INSPECTOR_GUIDANCE[SettingsCategoryId.PROVIDERS_MODELS]
    )

    assert "console defaults" not in source.lower()
    assert "Override current Console model" not in source
    assert guidance["Boundary"].endswith(f"are in {rail}")


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_inspector_excludes_console_sampling_ownership(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert (
            "Affected config: provider, model, endpoint, and credential source defaults"
            in text
        )
        # TASK-33002.6: the route names the rail's category, on purpose.
        # Review of PR #3057 (R1 #27), rewritten on purpose: the line named
        # "sampling and transport defaults"; the section it points at is
        # Console Behavior's global fallbacks.
        assert "Global fallbacks are in Console Behavior." in text
        assert "Console Defaults" not in text
        assert "streaming, and temperature" not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_lists_console_supported_catalog(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        # TASK-33007.4 (AC#6), rewritten on purpose: the catalog and the
        # manual-entry line left the card for the Inspector's closed
        # "config key" disclosure.
        card = screen.query_one("#settings-providers-models-card")
        disclosure = screen.query_one("#settings-provider-config-key", Collapsible)
        assert disclosure.collapsed is True
        catalog = screen.query_one("#settings-provider-catalog", Static)
        manual = screen.query_one("#settings-provider-manual-entry-policy", Static)
        for row in (catalog, manual):
            assert disclosure in row.ancestors
            assert card not in row.ancestors
        catalog_line = str(catalog.renderable)
        assert catalog_line.startswith("Provider catalog")
        # task-180: the catalog line shows grouped human display names, never
        # a raw config-key dump.
        for display_name in (
            "OpenAI",
            "Anthropic",
            "Custom OpenAI-compatible",
            "Custom OpenAI-compatible #2",
            "llama.cpp",
            "vLLM (legacy alias)",
        ):
            assert display_name in catalog_line
        assert "Cloud:" in catalog_line
        assert "Local:" in catalog_line
        assert "Custom & legacy aliases:" in catalog_line
        assert "local_vllm" not in catalog_line
        assert "custom_2" not in catalog_line
        assert str(manual.renderable) == (
            # Capture round 2, finding 8, rewritten on purpose: the list
            # calls the action "Enter provider ID", never "Manual".
            "Choose a provider in the open list (type to filter it), or its "
            "last row, Enter provider ID, for any other key."
        )


def test_settings_provider_select_options_use_display_names_and_grouping():
    """task-180: labels are human names, grouped Cloud -> Local -> legacy."""
    screen = SettingsScreen(_app(defaults={"provider": "openai", "model": "gpt-4.1"}))

    options = screen._provider_select_options()
    labels = [label for label, _value in options]
    values = [value for _label, value in options]

    assert labels[-1] == settings_screen_module.PROVIDER_MANUAL_SELECT_LABEL
    assert values[-1] == settings_screen_module.PROVIDER_MANUAL_SELECT_VALUE

    for label, value in options[:-1]:
        assert label != value, f"raw key rendered as display name: {value}"
        assert f"({value})" not in label, f"raw-key parenthetical in label: {label}"

    # Grouped ordering: Cloud first, then Local, then Custom & legacy aliases.
    assert labels.index("OpenAI") < labels.index("llama.cpp")
    assert labels.index("Anthropic") < labels.index("Ollama")
    assert labels.index("llama.cpp") < labels.index("llama.cpp (legacy alias)")
    assert labels.index("Ollama") < labels.index("Ollama (legacy alias)")
    assert labels.index("Mistral AI") < labels.index("Mistral AI (legacy alias)")
    assert labels.index("vLLM") < labels.index("vLLM (legacy alias)")
    # Every catalog key stays selectable for config compatibility.
    assert set(values[:-1]) == {
        entry.readiness_key for entry in screen._provider_catalog_entries()
    }


def test_settings_provider_display_names_cover_every_catalog_key():
    """task-180: no catalog entry falls back to a raw or title-cased key."""
    screen = SettingsScreen(_app(defaults={"provider": "openai", "model": "gpt-4.1"}))

    for entry in screen._provider_catalog_entries():
        assert entry.readiness_key in PROVIDER_DISPLAY_NAMES, (
            f"missing display name for provider key: {entry.readiness_key}"
        )


def test_settings_provider_catalog_summary_groups_display_names():
    screen = SettingsScreen(_app(defaults={"provider": "openai", "model": "gpt-4.1"}))

    summary = screen._provider_catalog_summary()

    assert summary.startswith("Provider catalog")
    assert summary.index("Cloud:") < summary.index("Local:")
    assert summary.index("Local:") < summary.index("Custom & legacy aliases:")
    assert "Mistral AI" in summary
    for raw_key in ("local_llamacpp", "local_ollama", "local_vllm", "custom_2", "zai"):
        assert raw_key not in summary


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_toast_states_failure_reason(monkeypatch, request):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append((message, kwargs))

        screen.action_settings_test_category()

        assert toasts, "provider test produced no toast"
        message, kwargs = toasts[-1]
        assert message.startswith("Configuration check blocked:")
        assert "Missing API key" in message
        assert kwargs.get("severity") == "warning"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_toast_states_success(request):
    # task-15270: this must use a NON-url-based provider. Ollama is in
    # URL_BASED_PROVIDER_KEYS, so once the harness stopped booting with an
    # empty config it acquired a real endpoint, and a passing readiness test
    # took the task-191 live-probe branch instead: that returns BEFORE
    # notifying (so "no toast") and opens a real socket to 127.0.0.1:11434.
    # The probe-inclusive toast is already covered by
    # test_settings_provider_test_toast_folds_in_reachable_endpoint_probe; the
    # branch left uncovered is the plain no-network one.
    # TASK-33005.4 (rewritten on purpose): a key-based cloud provider no
    # longer reaches it -- 't' checks its key by a model listing (ADR-012
    # amendment 2026-09-26) -- so an in-process keyless provider stands in.
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "mlx_lm", "model": "mlx-model"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        assert screen._provider_live_probe_base_url() == "", (
            "this test's subject is the no-probe branch; a probe URL means it "
            "is silently retesting the sibling probe test instead"
        )
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append((message, kwargs))

        screen.action_settings_test_category()

        assert toasts, "provider test produced no toast"
        message, kwargs = toasts[-1]
        assert message == (
            "Configuration check complete: MLX-LM (Apple silicon) is configured; "
            "model mlx-model. Live generation has not been tested."
        )
        assert kwargs.get("severity") == "information"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_inspector_has_no_write_blocked_contradiction(request):
    """task-181: no panel claims writes are both allowed and blocked."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "Writes allowed: Yes" in text
        assert "Writes remain blocked" not in text
        assert "Mutation replay" not in text
        assert "Local-only: saves write your config file." in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_leads_with_readiness_before_manual_sync(request):
    """task-181: Overview starts with user-relevant readiness, not Manual Sync."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        card = screen.query_one("#settings-overview-card")
        statics = [str(widget.renderable) for widget in card.query(Static)]
        card_text = " ".join(statics)

        def _first_index(fragment: str) -> int:
            for index, static_text in enumerate(statics):
                if fragment in static_text:
                    return index
            raise AssertionError(f"{fragment!r} not found in overview card: {statics}")

        assert "Manual Sync v2" not in card_text
        # task-1369: the lead readiness section is titled "Status" now.
        assert _first_index("Status") < _first_index("Manual sync")
        assert _first_index("Config path") < _first_index("Manual sync")
        assert _first_index("Privacy") < _first_index("Manual sync")
        assert _first_index("Manual sync") < _first_index("Where changes happen")


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_renders_primary_user_tasks_before_diagnostics(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        card = screen.query_one("#settings-overview-card")
        primary = card.query_one("#settings-overview-primary")
        rows = list(primary.query(".settings-detail-row"))

        assert [row.id for row in rows] == [
            "settings-overview-configuration",
            "settings-overview-last-connection-test",
            "settings-overview-storage-privacy",
            "settings-overview-sync",
        ]
        assert "handoff" not in " ".join(str(row.renderable).lower() for row in rows)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_picker_search_keeps_draft_endpoint_and_api_key(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        api_key = screen.query_one("#settings-provider-api-key", Input)
        endpoint.value = "https://draft.example/v1"
        api_key.value = "draft-provider-key"
        await pilot.pause()

        search = screen.query_one("#settings-provider-search", Input)
        search.value = "openai"
        await pilot.pause()

        assert screen.query_one("#settings-provider-endpoint-value", Input) is endpoint
        assert screen.query_one("#settings-provider-api-key", Input) is api_key
        assert endpoint.value == "https://draft.example/v1"
        assert api_key.value == "draft-provider-key"
        picker = screen.query_one("#settings-provider-picker", OptionList)
        headings = [
            picker.get_option_at_index(index)
            for index in range(picker.option_count)
            if str(picker.get_option_at_index(index).id or "").startswith(
                "provider-picker-group-"
            )
        ]
        assert headings
        assert all(option.disabled for option in headings)


def _focus_provider_control(screen) -> None:
    """Focus the one-row Provider control (TASK-33007.2)."""
    screen.query_one("#settings-provider-search", Input).focus()


def _provider_picker_option_index(
    picker: OptionList,
    *,
    provider_id: str | None = None,
    action: str | None = None,
) -> int:
    for index in range(picker.option_count):
        option = picker.get_option_at_index(index)
        if (
            provider_id is not None
            and getattr(option, "provider_id", None) == provider_id
        ):
            return index
        if action is not None and getattr(option, "action", None) == action:
            return index
    raise AssertionError(
        f"picker option not found: provider_id={provider_id!r}, action={action!r}"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_picker_initial_known_provider_enter_is_noop_for_drafts(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        picker = screen.query_one("#settings-provider-picker", OptionList)
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        api_key = screen.query_one("#settings-provider-api-key", Input)
        endpoint.value = "https://draft.example/v1"
        api_key.value = "draft-provider-key"
        await pilot.pause()

        highlighted = picker.get_option_at_index(picker.highlighted)
        assert getattr(highlighted, "provider_id", None) == "openai"

        # TASK-33007.2, rewritten on purpose: the list never takes focus; the
        # Provider control opens it (Down) and chooses (Enter).
        screen.query_one("#settings-provider-search", Input).focus()
        await pilot.press("down", "enter")
        await pilot.pause()

        assert screen._provider_setting_values_mapping()["provider"] == "OpenAI"
        assert screen.query_one("#settings-provider-endpoint-value", Input) is endpoint
        assert screen.query_one("#settings-provider-api-key", Input) is api_key
        assert endpoint.value == "https://draft.example/v1"
        assert api_key.value == "draft-provider-key"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_picker_initial_unknown_provider_is_selected_exactly(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "Exact_Custom-ID",
        "model": "custom-model",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        picker = screen.query_one("#settings-provider-picker", OptionList)
        highlighted = picker.get_option_at_index(picker.highlighted)

        assert getattr(highlighted, "provider_id", None) == "Exact_Custom-ID"
        assert (
            screen.query_one("#settings-provider-manual-value", Input).value
            == "Exact_Custom-ID"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_picker_saved_unknown_activation_is_exact_noop(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "Exact_Custom-ID",
        "model": "custom-model",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        picker = screen.query_one("#settings-provider-picker", OptionList)
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        api_key = screen.query_one("#settings-provider-api-key", Input)
        manual = screen.query_one("#settings-provider-manual-value", Input)
        model = screen.query_one("#settings-model-value", Input)
        endpoint.value = "https://draft.example/v1"
        api_key.value = "draft-provider-key"
        await pilot.pause()

        highlighted = picker.get_option_at_index(picker.highlighted)
        assert getattr(highlighted, "provider_id", None) == "Exact_Custom-ID"
        assert manual.value == "Exact_Custom-ID"

        # TASK-33007.2, rewritten on purpose: the Provider control opens the
        # list and chooses; focus stays on the one Tab stop.
        search = screen.query_one("#settings-provider-search", Input)
        search.focus()
        await pilot.press("down", "enter")
        await pilot.pause()

        assert host._exception is None
        assert search.has_focus
        assert screen.query_one("#settings-provider-endpoint-value", Input) is endpoint
        assert screen.query_one("#settings-provider-api-key", Input) is api_key
        assert endpoint.value == "https://draft.example/v1"
        assert api_key.value == "draft-provider-key"
        assert manual.value == "Exact_Custom-ID"
        assert (
            screen.query_one("#settings-provider-value", Select).value == "__manual__"
        )
        assert (
            screen._provider_setting_values_mapping()["provider"] == "Exact_Custom-ID"
        )
        assert screen._provider_setting_values_mapping()["model"] == "custom-model"
        assert model.value == "custom-model"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_picker_filter_clear_restores_current_highlight(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        search = screen.query_one("#settings-provider-search", Input)
        picker = screen.query_one("#settings-provider-picker", OptionList)

        search.value = "anthropic"
        await pilot.pause()
        assert (
            getattr(picker.get_option_at_index(picker.highlighted), "provider_id", None)
            == "anthropic"
        )

        search.value = ""
        await pilot.pause()
        assert (
            getattr(picker.get_option_at_index(picker.highlighted), "provider_id", None)
            == "openai"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_picker_filtered_selection_uses_provider_lifecycle(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    app.app_config["api_settings"] = {
        "anthropic": {"model": "claude-3-7-sonnet-latest"}
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        search = screen.query_one("#settings-provider-search", Input)

        # TASK-33007.2, rewritten on purpose: typing in the Provider control
        # filters the list, and Enter chooses.
        search.focus()
        await pilot.press(*"anthropic", "enter")
        await pilot.pause()

        assert screen._provider_setting_values_mapping()["provider"] == "anthropic"
        assert (
            screen.query_one("#settings-model-value", Input).value
            == "claude-3-7-sonnet-latest"
        )
        assert str(
            screen.query_one("#settings-category-providers-models", Button).label
        ).endswith(" *")


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_picker_no_match_is_honest_with_manual_action(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        search = screen.query_one("#settings-provider-search", Input)
        picker = screen.query_one("#settings-provider-picker", OptionList)

        search.value = "provider-that-does-not-exist"
        await pilot.pause()

        status = screen.query_one("#settings-provider-search-status", Static)
        assert "No catalog providers match" in str(status.renderable)
        manual_index = _provider_picker_option_index(picker, action="enter_provider_id")
        assert picker.get_option_at_index(manual_index).disabled is False


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_provider", ["OpenAI", "Exact_Custom-ID"])
@private_profile_test
async def test_settings_provider_picker_enter_provider_id_focuses_manual_field(
    request,
    saved_provider,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": saved_provider,
        "model": "saved-model",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        # TASK-33007.2, rewritten on purpose: typed into the Provider control,
        # a filter with no match leaves only the manual action, and Enter
        # chooses it.
        _focus_provider_control(screen)
        await pilot.press(*"provider-that-does-not-exist", "enter")
        await pilot.pause()

        manual = screen.query_one("#settings-provider-manual-value", Input)
        assert manual.disabled is False
        assert manual.has_focus, repr(host.focused)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_picker_rejects_unsupported_manual_id_without_losing_drafts(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        # TASK-33007.2, rewritten on purpose: typed into the Provider control,
        # a filter with no match leaves only the manual action, and Enter
        # chooses it.
        _focus_provider_control(screen)
        await pilot.press(*"provider-that-does-not-exist", "enter")
        await pilot.pause()
        manual = screen.query_one("#settings-provider-manual-value", Input)
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        api_key = screen.query_one("#settings-provider-api-key", Input)
        model = screen.query_one("#settings-model-value", Input)
        endpoint.value = "https://draft.example/v1"
        api_key.value = "draft-provider-key"
        model.value = "draft-model"
        await pilot.pause()

        manual.value = "Exact_Custom-ID"
        await pilot.pause()

        assert host._exception is None
        assert manual.value == "Exact_Custom-ID"
        assert screen._provider_widget_value() == "openai"
        values = screen._provider_setting_values_mapping()
        assert values["provider"] == "OpenAI"
        assert values["model"] == "draft-model"
        assert endpoint.value == "https://draft.example/v1"
        assert api_key.value == "draft-provider-key"
        assert "Choose a listed provider or enter a supported alias" in _visible_text(
            screen
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_picker_supported_manual_alias_uses_catalog_lifecycle(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        # TASK-33007.2, rewritten on purpose: typed into the Provider control,
        # a filter with no match leaves only the manual action, and Enter
        # chooses it.
        _focus_provider_control(screen)
        await pilot.press(*"provider-that-does-not-exist", "enter")
        await pilot.pause()

        manual = screen.query_one("#settings-provider-manual-value", Input)
        manual.value = "LOCAL-OLLAMA"
        await pilot.pause()

        assert host._exception is None
        assert (
            screen.query_one("#settings-provider-value", Select).value == "local_ollama"
        )
        assert screen._provider_setting_values_mapping()["provider"] == "local_ollama"


@pytest.mark.asyncio
@pytest.mark.parametrize("alias, canonical_provider", PERSISTED_PROVIDER_ALIASES)
@private_profile_test
async def test_settings_provider_picker_persistence_alias_uses_catalog_lifecycle(
    request,
    alias,
    canonical_provider,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        screen._show_provider_manual_editor("OpenAI")
        manual = screen.query_one("#settings-provider-manual-value", Input)

        manual.value = alias
        await pilot.pause()

        assert host._exception is None
        assert (
            screen.query_one("#settings-provider-value", Select).value
            == canonical_provider
        )
        assert (
            screen._provider_setting_values_mapping()["provider"] == canonical_provider
        )
        assert manual.value == ""
        assert manual.disabled is True


@pytest.mark.asyncio
@pytest.mark.parametrize("alias, canonical_provider", PERSISTED_PROVIDER_ALIASES)
@private_profile_test
async def test_settings_provider_picker_persistence_alias_saves_canonical_provider(
    request,
    monkeypatch,
    alias,
    canonical_provider,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        screen._show_provider_manual_editor("OpenAI")
        manual = screen.query_one("#settings-provider-manual-value", Input)

        manual.value = alias
        await pilot.pause()
        await pilot.click("#settings-save-category")
        await pilot.pause()

        assert host._exception is None

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["chat_defaults"]["provider"] == canonical_provider
    assert app.app_config["chat_defaults"]["provider"] == canonical_provider


@pytest.mark.asyncio
@private_profile_test
async def test_settings_picker_legacy_alias_row_selects_saves_and_reloads(request):
    """TASK-33002.5 AC#6: a "(legacy alias)" row stays selectable end to end.

    The real writer runs on this private profile's TLDW_CONFIG_PATH (no mocked
    config writer). Picking the labelled row saves the legacy key itself, not
    the key it aliases, and Settings reopened on the reloaded config lands on
    the same labelled row.
    """

    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    config_path = await asyncio.to_thread(_private_config_path)

    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        # TASK-33007.2, rewritten on purpose: the row is chosen by typing in
        # the Provider control (the list never takes focus) and Enter.
        _focus_provider_control(screen)
        await pilot.press(*"local_llamacpp")
        await pilot.pause()
        picker = screen.query_one("#settings-provider-picker", OptionList)
        index = _provider_picker_option_index(picker, provider_id="local_llamacpp")
        assert str(picker.get_option_at_index(index).prompt) == (
            "llama.cpp (legacy alias)"
        )
        assert picker.highlighted == index
        await pilot.press("enter")
        await pilot.pause()
        assert (
            screen.query_one("#settings-provider-value", Select).value
            == "local_llamacpp"
        )
        screen.query_one("#settings-model-value", Input).value = "legacy-model"
        await pilot.click("#settings-save-category")
        await pilot.pause()
        assert host._exception is None

    saved = tomllib.loads(
        await asyncio.to_thread(config_path.read_text, encoding="utf-8")
    )
    assert saved["chat_defaults"]["provider"] == "local_llamacpp"
    runtime = config_module.load_cli_config_and_ensure_existence(force_reload=True)
    assert runtime["chat_defaults"]["provider"] == "local_llamacpp"

    reopened = _build_test_app()
    reopened.app_config["chat_defaults"] = dict(runtime["chat_defaults"])
    host = DestinationHarness(reopened, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        picker = screen.query_one("#settings-provider-picker", OptionList)
        option = picker.get_option_at_index(picker.highlighted)
        assert getattr(option, "provider_id", None) == "local_llamacpp"
        assert str(option.prompt) == "llama.cpp (legacy alias)"


@pytest.mark.asyncio
@pytest.mark.parametrize("alias, canonical_provider", PERSISTED_PROVIDER_ALIASES)
@private_profile_test
async def test_settings_provider_picker_current_alias_preserves_connection_drafts(
    request,
    alias,
    canonical_provider,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": canonical_provider,
        "model": "saved-model",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        api_key = screen.query_one("#settings-provider-api-key", Input)
        endpoint.value = "https://draft.example/v1"
        api_key.value = "draft-provider-key"
        await pilot.pause()

        screen._show_provider_manual_editor(canonical_provider)
        manual = screen.query_one("#settings-provider-manual-value", Input)
        manual.value = alias
        await pilot.pause()

        assert (
            screen._provider_setting_values_mapping()["provider"] == canonical_provider
        )
        assert endpoint.value == "https://draft.example/v1"
        assert api_key.value == "draft-provider-key"
        assert manual.value == ""
        assert manual.disabled is True


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_size", [(180, 50), (80, 24)])
@private_profile_test
async def test_settings_provider_picker_geometry_is_bounded_and_non_overlapping(
    request,
    terminal_size,
):
    """TASK-33007.2, rewritten on purpose: the provider list no longer sits
    open at six rows. At rest it is hidden; opened from the Provider control
    it is bounded and lies between the Provider row and the API key row."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=terminal_size) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        search = screen.query_one("#settings-provider-search", Input)
        picker = screen.query_one("#settings-provider-picker", OptionList)
        api_key_row = screen.query_one("#settings-provider-api-key-row")
        assert not picker.display

        search.focus()
        await pilot.press("down")
        await pilot.pause()
        regions = [search.region, picker.region, api_key_row.region]

        for index in range(len(regions) - 1):
            upper, lower = regions[index : index + 2]
            assert not upper.overlaps(lower), (
                f"provider controls overlap at {terminal_size}: {upper} vs {lower}"
            )
            assert upper.bottom <= lower.y
        assert 4 <= picker.region.height <= 10
        assert picker.virtual_size.height > picker.container_size.height


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_api_key_focus_style_has_no_underline(request):
    """task-185 in passing: focused inputs must not underline placeholder copy."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        api_key_input = screen.query_one("#settings-provider-api-key", Input)
        api_key_input.focus()
        await pilot.pause()

        assert api_key_input.has_focus
        text_style = api_key_input.styles.text_style
        assert text_style is not None
        assert "underline" not in str(text_style)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_model_defaults_appear_before_reference_copy(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        card = screen.query_one("#settings-providers-models-card")
        defaults = card.query_one("#settings-generation-defaults", Collapsible)
        temperature = card.query_one("#settings-model-profile-temperature", Input)

        # TASK-33007.5, rewritten on purpose: the "Selected model defaults"
        # heading is gone; the open disclosure's title names the pair.
        assert str(defaults.title) == "Model defaults · OpenAI · gpt-4.1"
        assert defaults in temperature.ancestors
        # TASK-33007.4 (AC#6), rewritten on purpose: no reference copy
        # follows the defaults in the card any more; all five rows live in
        # the Inspector's closed "config key" disclosure.
        disclosure = screen.query_one("#settings-provider-config-key", Collapsible)
        assert disclosure.collapsed is True
        for selector in (
            "#settings-provider-catalog",
            "#settings-provider-catalog-policy",
            "#settings-provider-manual-entry-policy",
            "#settings-provider-sampling-route",
            "#settings-provider-endpoint-key",
        ):
            assert not card.query(selector), selector
            assert disclosure in screen.query_one(selector).ancestors, selector


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_connect_block_precedes_open_model_defaults(request):
    """task-189: Connect (provider/model/endpoint/credentials/test) leads the
    category. TASK-33007.5, rewritten on purpose (was
    ``test_settings_provider_connect_block_precedes_collapsed_generation_defaults``):
    the defaults are open as "Model defaults · <pair>", core rows first, and
    the samplers sit in a closed Sampling disclosure inside it."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        card = screen.query_one("#settings-providers-models-card")
        widgets = list(card.query("*"))
        disclosure = card.query_one("#settings-generation-defaults", Collapsible)
        disclosure_index = widgets.index(disclosure)
        connect_index = widgets.index(
            card.query_one("#settings-provider-connect-title")
        )

        assert disclosure.collapsed is False
        assert str(disclosure.title) == "Model defaults · OpenAI · gpt-4.1"
        sampling = disclosure.query_one("#settings-model-sampling", Collapsible)
        assert sampling.collapsed is True

        for selector in (
            "#settings-provider-value",
            "#settings-model-value",
            "#settings-provider-endpoint-value",
            # TASK-33007.2, rewritten on purpose: the Credentials status line
            # is the API key row's Source word now.
            "#settings-provider-key-status",
            "#settings-provider-api-key",
            "#settings-provider-api-key-clear",
            "#settings-provider-credential-env-var",
            "#settings-provider-readiness",
            "#settings-test-provider",
        ):
            index = widgets.index(card.query_one(selector))
            assert connect_index < index < disclosure_index, selector

        for selector in (
            "#settings-model-profile-temperature",
            "#settings-model-profile-reasoning-effort",
            "#settings-model-profile-streaming",
        ):
            field = card.query_one(selector)
            assert disclosure in field.ancestors, selector
            assert sampling not in field.ancestors, selector
        for selector in (
            "#settings-model-profile-top-p",
            "#settings-model-profile-top-k",
            "#settings-provider-generation-support",
        ):
            assert sampling in card.query_one(selector).ancestors, selector


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_unavailable_fields_are_named_by_the_sampling_line(
    request,
):
    """task-189: gated fields are hidden and named, never drawn as
    'Unavailable for <provider>' placeholders. TASK-33007.5, rewritten on
    purpose (was ``test_settings_provider_unavailable_fields_render_single_summary_line``):
    the names come from Chat settings' formatter -- the Sampling title names
    or counts them in one row, and the opened disclosure lists them."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        # TASK-33001.2: the summary names exactly the rows the request drops.
        # llama.cpp's request carries reasoning effort and a thinking budget
        # (chat_template_kwargs / reasoning_budget_tokens), so only these hide.
        summary = screen.query_one("#settings-provider-generation-support", Static)
        sampling = screen.query_one("#settings-model-sampling", Collapsible)
        assert (
            str(summary.renderable)
            == "llama.cpp does not accept: Reasoning summary, Verbosity, Thinking."
        )
        assert not summary.has_class("settings-gated-profile-hidden")
        assert str(sampling.title).startswith("Sampling · all inherit · ")
        assert "llama.cpp" in str(sampling.title)
        for row_id in (
            "#settings-model-profile-reasoning-summary-row",
            "#settings-model-profile-verbosity-row",
            "#settings-model-profile-thinking-effort-row",
        ):
            assert screen.query_one(row_id).has_class(
                "settings-gated-profile-hidden"
            ), row_id
        for row_id in (
            "#settings-model-profile-reasoning-effort-row",
            "#settings-model-profile-thinking-budget-tokens-row",
            "#settings-model-profile-min-p-row",
            "#settings-model-profile-top-k-row",
        ):
            assert not screen.query_one(row_id).has_class(
                "settings-gated-profile-hidden"
            ), row_id
        assert "Unavailable for" not in _visible_text(screen)

        # Dynamic provider sync must be idempotent and re-show supported rows.
        screen._sync_provider_model_profile_widgets("openai", "gpt-4.1")
        await pilot.pause()

        assert (
            str(summary.renderable)
            == "OpenAI does not accept: Min P, Top K, Thinking, Thinking budget."
        )
        assert not screen.query_one(
            "#settings-model-profile-reasoning-effort-row"
        ).has_class("settings-gated-profile-hidden")
        for row_id in (
            "#settings-model-profile-thinking-effort-row",
            "#settings-model-profile-min-p-row",
            "#settings-model-profile-top-k-row",
        ):
            assert screen.query_one(row_id).has_class(
                "settings-gated-profile-hidden"
            ), row_id


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("Anthropic", "claude-sonnet-4-5"),
        ("anthropic", "claude-sonnet-5"),
        ("OpenAI", "gpt-5"),
        ("moonshot", "kimi-k3"),
        ("moonshot", "moonshot-v1-8k"),
        ("llama_cpp", "qwen"),
        ("custom_2", "private-model"),
        ("acme-private-llm", "any"),
    ],
)
def test_settings_model_profile_rows_ask_the_request_field_decision(provider, model):
    """TASK-33001.2: every model-default row asks supported_generation_fields
    for the draft provider AND model -- no sampler is supported by default."""
    from tldw_chatbook.Chat.console_provider_support import (
        supported_generation_fields,
    )
    from tldw_chatbook.UI.Screens.settings_screen import (
        PROVIDER_MODEL_PROFILE_FIELD_KEYS,
        SettingsScreen,
    )

    screen = SettingsScreen.__new__(SettingsScreen)
    screen.app_instance = None  # no app config, so no endpoint registry
    expected = supported_generation_fields(provider, model)

    assert {
        field
        for draft_key, field in PROVIDER_MODEL_PROFILE_FIELD_KEYS.items()
        if screen._model_profile_field_supported(provider, draft_key, model)
    } == expected


def test_settings_generation_summary_names_every_hidden_row():
    """TASK-33001.2: one line names the rows Anthropic's request drops.

    TASK-33007.5, rewritten on purpose: Settings' own "Hidden for ..." copy
    is gone; the hidden set is formatted by Chat settings' line, so both
    surfaces name the same fields in the same words."""
    from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
    from tldw_chatbook.UI.Settings_Modules.settings_field_rows import (
        hidden_model_default_fields,
    )
    from tldw_chatbook.Widgets.Console.console_settings_field_row import (
        hidden_fields_list,
    )

    screen = SettingsScreen.__new__(SettingsScreen)
    screen.app_instance = None  # no app config, so no endpoint registry

    def copy(provider, name, model):
        return hidden_fields_list(
            name, hidden_model_default_fields(screen, provider, model)
        )

    assert copy("anthropic", "Anthropic", "claude-sonnet-4-5") == (
        "Anthropic does not accept: Min P, Seed, Presence penalty, Frequency "
        "penalty, Reasoning effort, Reasoning summary, Verbosity."
    )
    assert copy("anthropic", "Anthropic", "claude-sonnet-5") == (
        "Anthropic does not accept: Min P, Seed, Presence penalty, Frequency "
        "penalty, Reasoning effort, Reasoning summary, Verbosity, Thinking budget."
    )
    assert copy("openai", "OpenAI", "gpt-5") == (
        "OpenAI does not accept: Min P, Top K, Thinking, Thinking budget."
    )


@pytest.mark.asyncio
@private_profile_test
def test_settings_model_default_save_leaves_values_for_hidden_rows_untouched(request):
    """TASK-33001.2 AC#9: a saved value for a now-hidden field stays in config.

    The Settings writer used to pop every unsupported field from the saved
    profile; it now leaves the fields the request drops exactly as saved.
    Every row is passed as dirty, so a blank hidden row would be deleted
    and only the support guard keeps it.
    """
    from tldw_chatbook.UI.Screens.settings_screen import (
        PROVIDER_MODEL_PROFILE_FIELD_KEYS,
        SettingsScreen,
    )

    screen = SettingsScreen.__new__(SettingsScreen)
    screen.app_instance = None  # no app config, so no endpoint registry
    saved = {
        "claude-sonnet-4-5": {
            "temperature": 0.8,
            "min_p": 0.05,
            "seed": 7,
            "reasoning_summary": "auto",
        },
        "sibling": {"temperature": 0.4},
    }
    screen._provider_model_defaults = lambda _provider: saved
    values = {draft_key: "" for draft_key in PROVIDER_MODEL_PROFILE_FIELD_KEYS}
    values["model_profile_temperature"] = 0.3

    updated = screen._updated_model_defaults_for_values(
        "anthropic",
        "claude-sonnet-4-5",
        values,
        dirty_keys=set(PROVIDER_MODEL_PROFILE_FIELD_KEYS),
    )

    assert updated == {
        "claude-sonnet-4-5": {
            "temperature": 0.3,
            "min_p": 0.05,
            "seed": 7,
            "reasoning_summary": "auto",
        },
        "sibling": {"temperature": 0.4},
    }


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_toast_folds_in_reachable_endpoint_probe(
    request,
    monkeypatch,
):
    """task-191: URL-based providers get a live probe folded into the toast."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "Ollama", "model": "llama3"}
    app.app_config["api_settings"] = {"ollama": {"api_url": "http://127.0.0.1:11434"}}
    probe_calls = []

    async def fake_probe(base_url, **kwargs):
        probe_calls.append((base_url, kwargs))
        return SettingsEndpointProbeOutcome(
            reachable=True,
            summary="reachable (3 models)",
            model_count=3,
        )

    monkeypatch.setattr(
        settings_endpoint_probe_module,
        "probe_settings_endpoint",
        fake_probe,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append((message, kwargs))

        screen.action_settings_test_category()

        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and not toasts:
            await pilot.pause(0.01)

        assert probe_calls == [
            (
                "http://127.0.0.1:11434",
                {
                    "provider": "ollama",
                    "purpose": SettingsEndpointProbePurpose.CHAT_CATALOG,
                },
            )
        ]
        message, kwargs = toasts[-1]
        # TASK-33002 rider: the reachable toast states generation once.
        assert message == (
            "Configuration check complete: Ollama is configured; model llama3. "
            "Model listing reached; generation not tested."
        )
        assert kwargs.get("severity") == "information"
        rows = dict(_provider_test_rows_of(screen._provider_test_result))
        assert rows["Endpoint"] == "http://127.0.0.1:11434 · model listing reached"
        assert rows["Generation"] == "not tested"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_toast_reports_unreachable_endpoint(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "Ollama", "model": "llama3"}
    app.app_config["api_settings"] = {"ollama": {"api_url": "http://127.0.0.1:11434"}}

    async def fake_probe(base_url, **kwargs):
        return SettingsEndpointProbeOutcome(
            reachable=False,
            summary="unreachable: connection refused",
            category="connection_refused",
        )

    monkeypatch.setattr(
        settings_endpoint_probe_module,
        "probe_settings_endpoint",
        fake_probe,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append((message, kwargs))

        screen.action_settings_test_category()

        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and not toasts:
            await pilot.pause(0.01)

        message, kwargs = toasts[-1]
        # TASK-33002.2 AC#2/AC#6: the first row and the toast lead with the
        # failure and its next step, not with "configuration is complete".
        assert message == (
            "Model listing failed (connection refused) — start the server or "
            "check the URL; generation not tested."
        )
        assert kwargs.get("severity") == "warning"
        # [0] is the Readiness word (TASK-33005.3); the failure leads the rest.
        assert _provider_test_rows_of(screen._provider_test_result)[1] == (
            "Endpoint",
            (
                "http://127.0.0.1:11434 · model listing failed (connection refused) "
                "— start the server or check the URL"
            ),
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_does_not_treat_missing_models_route_as_chat_failure(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "Ollama", "model": "llama3"}
    app.app_config["api_settings"] = {"ollama": {"api_url": "http://127.0.0.1:11434"}}

    async def fake_probe(base_url, **kwargs):
        return SettingsEndpointProbeOutcome(
            state="model_listing_unavailable",
            category="http_status",
            summary="Model listing unavailable; chat endpoint not tested",
        )

    monkeypatch.setattr(
        settings_endpoint_probe_module,
        "probe_settings_endpoint",
        fake_probe,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append((message, kwargs))

        screen.action_settings_test_category()

        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and not toasts:
            await pilot.pause(0.01)

        message, kwargs = toasts[-1]
        assert message == (
            "Configuration valid; model listing unavailable; "
            "chat endpoint and generation not tested."
        )
        assert kwargs.get("severity") == "warning"
        assert "model listing unavailable" in screen._provider_test_result
        assert "model listing failed" not in screen._provider_test_result


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_rerun_reports_each_endpoint_fact_once(
    request, monkeypatch
):
    """TASK-33001.3: a second Test on one draft shows only the new probe.

    The first probe fails; the second is held in flight, then reaches the
    endpoint. The real ProviderTestEvidenceStore keeps the first result between
    the runs, so a stored copy must never reach the second run's result line.
    """
    from tldw_chatbook.Chat.provider_test_evidence import ProviderTestEvidenceStore

    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "Ollama", "model": "llama3"}
    app.app_config["api_settings"] = {"ollama": {"api_url": "http://127.0.0.1:11434"}}
    outcomes = [
        SettingsEndpointProbeOutcome(
            reachable=False,
            summary="unreachable: connection refused",
            category="connection_refused",
        ),
        SettingsEndpointProbeOutcome(
            state="reachable",
            summary="reachable (1 model)",
            model_ids=("llama3",),
        ),
    ]
    second_started = asyncio.Event()
    release_second = asyncio.Event()

    async def fake_probe(base_url, **kwargs):
        outcome = outcomes.pop(0)
        if not outcomes:
            second_started.set()
            await release_second.wait()
        return outcome

    monkeypatch.setattr(
        settings_endpoint_probe_module,
        "probe_settings_endpoint",
        fake_probe,
    )
    host = DestinationHarness(app, "settings")

    def assert_each_fact_once(result: str) -> None:
        # TASK-33002.2: labelled rows, each label once, no pipe dump.
        rows = _provider_test_rows_of(result)
        labels = [label for label, _text in rows]
        # TASK-33005.3: the Readiness word leads the five fact rows.
        assert labels[0] == "Readiness", result
        assert sorted(labels[1:]) == sorted(
            ("Config", "Key", "Endpoint", "Model", "Generation")
        ), result
        assert " | " not in result
        assert result.count("model listing") == 1, result
        assert dict(rows)["Generation"] == "not tested", result

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        assert type(screen._provider_evidence_store()) is ProviderTestEvidenceStore
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append((message, kwargs))

        screen.action_settings_test_category()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        first = screen._provider_test_result
        assert "model listing failed (connection refused)" in first
        assert_each_fact_once(first)

        screen.action_settings_test_category()
        await asyncio.wait_for(second_started.wait(), timeout=2)
        in_flight = screen._provider_test_result
        assert "checking the model listing" in in_flight
        assert "model listing failed" not in in_flight
        assert_each_fact_once(in_flight)

        release_second.set()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        second = screen._provider_test_result
        assert "model listing reached" in second
        assert "model listing failed" not in second
        assert "checking the model listing" not in second
        assert dict(_provider_test_rows_of(second))["Model"] == (
            "llama3 · listed by the server"
        )
        assert_each_fact_once(second)
        rendered = screen.query_one("#settings-provider-test-result", Static)
        assert str(rendered.renderable) == second

        message, kwargs = toasts[-1]
        assert kwargs.get("severity") == "information"
        assert "failed" not in message
        assert message.count("generation not tested") == 1, message


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_checks_cloud_keys_by_listing_not_endpoint_probe(
    request, monkeypatch
):
    """task-191 / TASK-33005.4 (rewritten on purpose; was
    ``test_settings_provider_test_skips_probe_for_cloud_providers``): a cloud
    provider never gets the local endpoint probe, and since the ADR-012
    amendment of 2026-09-26 its 't' is one authenticated model listing
    through the discovery client -- the key check -- instead of the old
    local-only toast."""
    from tldw_chatbook.LLM_Provider_Catalog import (
        openai_compatible_model_discovery as discovery_module,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.providers_models = {"OpenAI": ["gpt-4.1"]}
    probe_calls = []
    listed = []

    async def fake_probe(base_url, **kwargs):
        probe_calls.append(base_url)
        return SettingsEndpointProbeOutcome(reachable=True, summary="reachable")

    def listing(request):
        listed.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"data": [{"id": "gpt-4.1"}]})

    monkeypatch.setattr(
        settings_endpoint_probe_module,
        "probe_settings_endpoint",
        fake_probe,
    )
    monkeypatch.setattr(
        discovery_module,
        "build_httpx_async_client",
        lambda **kwargs: httpx.AsyncClient(
            transport=httpx.MockTransport(listing), **kwargs
        ),
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append((message, kwargs))

        screen.action_settings_test_category()
        await screen.workers.wait_for_complete()
        await pilot.pause()

        assert probe_calls == []
        assert listed == ["Bearer sk-test-not-a-real-key"]
        message, kwargs = toasts[-1]
        assert message.startswith("Key verified ")  # TASK-34100.2 AC#2
        assert message.endswith(
            " — key accepted (1 model listed) · generation not tested."
        )
        assert kwargs.get("severity") == "information"
        rows = dict(_provider_test_rows_of(screen._provider_test_result))
        assert rows["Key"] == (
            "from env var OPENAI_API_KEY · key accepted (1 model listed)"
        )
        assert rows["Generation"] == "not tested"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_lists_endpoint_before_a_model_is_chosen(
    monkeypatch, request
):
    """TASK-33005.4 (AC#11; rewritten on purpose, was
    ``test_settings_provider_test_failure_skips_endpoint_probe``): a URL-based
    provider with no model used to skip the probe, although listing the
    server's models is how a first run finds one. It is listed now, and the
    result says what it found and that a model must still be chosen."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "Ollama", "model": ""}
    app.app_config["api_settings"] = {"ollama": {"api_url": "http://127.0.0.1:11434"}}
    probe_calls = []

    async def fake_probe(base_url, **kwargs):
        probe_calls.append(base_url)
        return SettingsEndpointProbeOutcome(
            state="reachable", summary="reachable", model_ids=("m-1", "m-2", "m-3")
        )

    monkeypatch.setattr(
        settings_endpoint_probe_module,
        "probe_settings_endpoint",
        fake_probe,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append((message, kwargs))

        screen.action_settings_test_category()
        await screen.workers.wait_for_complete()
        await pilot.pause()

        assert probe_calls == ["http://127.0.0.1:11434"]
        message, kwargs = toasts[-1]
        assert message == (
            "Model listing reached (3 models listed); choose a default model."
        )
        assert kwargs.get("severity") == "warning"
        rows = dict(_provider_test_rows_of(screen._provider_test_result))
        assert rows["Readiness"] == "Not ready · no model"
        assert rows["Model"] == "not set — choose a default model"
        assert rows["Endpoint"].endswith(" · model listing reached")


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_probe_settings_endpoint_counts_models_and_normalizes_path():
    seen_urls = []

    def handler(request):
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={"data": [{"id": "a"}, {"id": "b"}, {"id": "c"}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:9099/v1",
            http_client=client,
        )
    finally:
        await client.aclose()

    assert seen_urls == ["http://127.0.0.1:9099/v1/models"]
    assert outcome.reachable is True
    assert outcome.summary == "reachable (3 models)"
    assert outcome.model_count == 3


@pytest.mark.asyncio
@private_profile_test
async def test_field_search_folder_files_tree_width_guides_to_custom_widths_when_disabled(
    request,
):
    """A disabled Folder Files width search lands on its enabling control."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        screen._submit_category_search("Folder Files tree width")
        for _ in range(8):
            await pilot.pause()

        assert screen.active_category == SettingsCategoryId.APPEARANCE.value
        focused = host.focused
        assert focused is not None and focused.id == (
            "settings-appearance-library-media-custom-widths"
        ), f"focused={focused!r}"
        assert screen._active_settings_field_id == (
            "settings-appearance-library-media-custom-widths"
        )
        truthful_copy = (
            "Controls whether shared Library reader widths can be edited, "
            "including Folder Files tree width."
        )
        assert truthful_copy in _visible_text(screen)

        await pilot.press("enter")
        await pilot.pause()

        assert (
            screen._appearance_setting_values()["library_reader_custom_widths_enabled"]
            is True
        )
        assert truthful_copy in _visible_text(screen)
        assert "Enable shared Library reader widths" not in _visible_text(screen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected_summary"),
    (
        (
            httpx.ConnectError("All connection attempts failed"),
            "unreachable: connection error",
        ),
        (httpx.ConnectTimeout("timed out"), "unreachable: timeout"),
        (httpx.ReadTimeout("timed out"), "unreachable: timeout"),
        (httpx.RemoteProtocolError("bad response"), "unreachable: connection error"),
    ),
)
@pytest.mark.bootstrap_profile
async def test_probe_settings_endpoint_maps_transport_failures(
    failure, expected_summary
):
    def handler(request):
        raise failure

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:9099",
            http_client=client,
        )
    finally:
        await client.aclose()

    assert outcome.reachable is False
    assert outcome.summary == expected_summary


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_probe_settings_endpoint_reports_http_status_and_invalid_url():
    def handler(request):
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:9099",
            http_client=client,
        )
    finally:
        await client.aclose()

    assert outcome.reachable is False
    assert outcome.state == "model_listing_unavailable"
    assert outcome.category == "http_status"
    assert outcome.summary == "Model listing unavailable; chat endpoint not tested"

    invalid = await probe_settings_endpoint("")
    assert invalid.reachable is False
    assert invalid.summary == "unreachable: invalid endpoint URL"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_text_inputs_do_not_trigger_footer_shortcuts(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    saved = []

    class FakeAdapter:
        def save_values(self, section, values):
            saved.append((section, values))
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        adapter = screen.query_one("#settings-model-value", Input)
        adapter.value = "gpt-shortcut-check"
        screen.handle_model_value_changed(Input.Changed(adapter, adapter.value))
        await pilot.pause()
        screen._provider_test_result = None
        # TASK-33007.3, rewritten on purpose: the Model field users type in is
        # the Default model picker's; a typed id is a Custom ID edit there
        # (#settings-model-value is its hidden adapter).
        picker = screen.query_one("#settings-model-picker")
        model_input = picker.query_one("#model-search-picker-input", Input)
        picker.toggle_custom_mode()
        await pilot.pause()

        assert screen.app.focused is model_input

        await pilot.press("s", "r", "t")
        await pilot.pause()

        assert model_input.value == "srt"
        assert adapter.value == "srt"
        assert saved == []
        # TASK-366: editing a provider input (the model here) marks the last
        # Test Provider result stale rather than leaving a now-inaccurate verdict.
        assert screen._provider_test_result == screen._PROVIDER_TEST_STALE_COPY
        assert screen._settings_drafts

        screen.action_settings_save_category()
        screen.action_settings_test_category()
        screen.action_settings_revert_category()

        assert saved == []
        assert model_input.value == "srt"
        # TASK-366: editing a provider input (the model here) marks the last
        # Test Provider result stale rather than leaving a now-inaccurate verdict.
        assert screen._provider_test_result == screen._PROVIDER_TEST_STALE_COPY
        assert screen._settings_drafts


@pytest.mark.asyncio
@private_profile_test
async def test_settings_category_selection_updates_detail_and_inspector(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "Console Behavior" in text
        assert "Collapse large pasted chunks" in text
        assert "Control guide" in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_inspector_explains_visible_controls(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "Control guide" in text
        # TASK-33002 final review I2: the Control guide's model-field rows
        # read the one field table's help instead of private copy.
        for name in ("streaming", "temperature", "top_p", "max_tokens"):
            field = MODEL_CONFIG_FIELDS[name]
            assert f"{field.label}: {field.help}" in text
        assert (
            "Paste collapse: Only pasted chunks over the threshold become compact placeholders; "
            "typed text stays literal"
        ) in text
        assert "Threshold: Minimum pasted chunk size before collapse" in text
        assert (
            "Affected config: chat_defaults fallbacks plus Console composer paste behavior"
            not in text
        )
        assert "Mutation replay: disabled" not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_category_navigation_is_grouped_for_scan(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        for group_title in (
            "Core",
            "Interface",
            "Data & Privacy",
            "Troubleshooting",
            "Expert",
        ):
            assert group_title in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_active_category_uses_explicit_nav_marker(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)
        active = screen.query_one("#settings-category-advanced-config")
        inactive = screen.query_one("#settings-category-diagnostics")

        assert str(active.label) == "> Advanced Config"
        # task-1563: view-only categories carry a "(view)" badge in the rail.
        assert str(inactive.label) == "  Diagnostics (view)"
        assert active.has_class("settings-active-section")


def test_settings_active_category_focus_style_keeps_label_readable():
    """Deliberately rewritten for TASK-33003.6 AC#6: the active row's focus
    rule used to repeat the unfocused active rule, so focus on the current
    category was invisible. The intent is kept (a readable label: no
    reverse, bold underline), and the focused active row now also carries
    the thick focus edge that the unfocused one lacks."""
    from Tests.UI.test_non_obscuring_focus_contract import css_block

    css_path = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook/css/features/_settings.tcss"
    )
    css = css_path.read_text()
    active = "Button.settings-category-button.settings-active-section"
    focused = css_block(css, f"{active}:focus")
    rest = css_block(css, active)

    assert "reverse" not in focused
    assert "text-style: bold underline;" in focused
    assert "border-left: thick $ds-active-fg;" in focused
    assert "border-left" not in rest


def _styled_settings_host():
    """Settings under the production sheets, agentic_terminal registered."""
    from typing import ClassVar

    from Tests.UI.consolidated_css import APP_STYLESHEETS
    from tldw_chatbook.css.Themes.themes import agentic_terminal_theme

    class _StyledHost(DestinationHarness):
        CSS_PATH: ClassVar[list[str]] = [str(path) for path in APP_STYLESHEETS]

    host = _StyledHost(_build_test_app(), "settings")
    host.register_theme(agentic_terminal_theme)
    return host


def _rendered_cell(screen, x: int, y: int):
    """(glyph, fg, bg) the compositor paints at screen cell (x, y)."""
    position = 0
    for segment in screen._compositor.render_strips()[y]:
        if position + len(segment.text) > x:
            return (
                segment.text[x - position],
                segment.style.color,
                segment.style.bgcolor,
            )
        position += len(segment.text)
    raise AssertionError(f"({x}, {y}) is off screen")


def _wcag_ratio(first, second) -> float:
    from textual.color import Color

    from tldw_chatbook.css.Themes.themes import _contrast_ratio

    return _contrast_ratio(Color.from_rich_color(first), Color.from_rich_color(second))


@pytest.mark.asyncio
@private_profile_test
async def test_settings_rail_focus_draws_a_readable_edge_on_every_row(request):
    """TASK-33003.6 AC#3: a focused category row differs from the same row
    unfocused by a thick left edge at 3:1 or more against the row, for the
    active row and an inactive one, in agentic_terminal and a light theme.
    Focus swapped only the fill before (1.1:1), and not at all on the active
    row. The edge's column is blank at rest, so the label never moves."""
    host = _styled_settings_host()
    async with host.run_test(size=(211, 44)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        for theme in ("agentic_terminal", "textual-light"):
            host.theme = theme
            await pilot.pause()
            rows = [
                row
                for row in screen.query("Button.settings-category-button")
                if row.region.area
            ]
            active = next(r for r in rows if r.has_class("settings-active-section"))
            inactive = next(r for r in rows if r is not active)
            for row in (active, inactive):
                host.set_focus(None)
                await pilot.pause()
                label_at = str(
                    screen._compositor.render_strips()[row.region.y].text
                ).find(str(row.label).strip())
                glyph, _fg, rest_bg = _rendered_cell(screen, row.region.x, row.region.y)
                assert glyph == " ", (theme, row.id, glyph)
                row.focus()
                await pilot.pause()
                glyph, edge, _bg = _rendered_cell(screen, row.region.x, row.region.y)
                _, _, focus_bg = _rendered_cell(screen, row.region.x + 1, row.region.y)
                assert glyph == "█", (theme, row.id, glyph)
                assert _wcag_ratio(edge, rest_bg) >= 3.0, (theme, row.id)
                assert _wcag_ratio(edge, focus_bg) >= 3.0, (theme, row.id)
                assert (
                    str(screen._compositor.render_strips()[row.region.y].text).find(
                        str(row.label).strip()
                    )
                    == label_at
                ), (theme, row.id)


@pytest.mark.asyncio
@private_profile_test
async def test_providers_models_highlighted_option_is_a_readable_bar(request):
    """TASK-33003.6 AC#5: in Settings ▸ Providers & Models the highlighted
    provider differs from the other rows by 3:1 and its label stays AA on
    the bar, in agentic_terminal and a light theme. The shared OptionList
    contract painted $surface on $panel (1.12:1).

    TASK-33007.2, rewritten on purpose: the list opens only from the focused
    Provider control and never takes focus itself, so there is no focus
    outline over its rows and one state to measure: open, control focused.
    """
    host = _styled_settings_host()
    async with host.run_test(size=(211, 44)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        picker = screen.query_one("#settings-provider-picker", OptionList)
        screen.query_one("#settings-provider-search", Input).focus()
        await pilot.press("down", "down", "down")
        await pilot.pause()
        for theme in ("agentic_terminal", "textual-light"):
            host.theme = theme
            await pilot.pause()
            box = picker.content_region
            label = str(picker.get_option_at_index(picker.highlighted).prompt)
            strips = screen._compositor.render_strips()
            rows = {
                y: strips[y].text[box.x : box.right] for y in range(box.y, box.bottom)
            }
            needle = label.strip()
            row_y = next(y for y, text in rows.items() if needle in text)
            other_y = next(y for y, text in rows.items() if y != row_y and text.strip())
            ink_x = box.x + rows[row_y].index(needle)
            _, ink, bar = _rendered_cell(screen, ink_x, row_y)
            _, _, rest = _rendered_cell(screen, ink_x, other_y)
            assert _wcag_ratio(bar, rest) >= 3.0, (theme, bar, rest)
            assert _wcag_ratio(ink, bar) >= 4.5, (theme, ink, bar)


@pytest.mark.asyncio
@private_profile_test
async def test_providers_models_focused_button_keeps_its_contrast(request):
    """TASK-33003.6 AC#4: focus never lowers a Providers & Models button's
    contrast against the card. `#settings-shell Button:focus` painted the
    resting `$ds-surface-raised`; with Textual's focus tint on top, a focused
    default button fell toward the card on textual-light (1.08 -> 1.02:1).
    Review round 1: dropping that rule left the house tint, which sat closer
    to the card than the resting fill on 14 themes (paradise_virtua 2.47 ->
    1.12, earthy_nature 1.70 -> 1.07); FOCUS_FILL_VARIABLE pins those."""
    from tldw_chatbook.css.Themes.themes import ALL_THEMES

    themes = ("agentic_terminal", "textual-light", "paradise_virtua", "earthy_nature")
    host = _styled_settings_host()
    for theme in ALL_THEMES:
        if theme.name in themes:
            host.register_theme(theme)
    async with host.run_test(size=(211, 44)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        button = screen.query_one("#settings-test-provider", Button)
        button.scroll_visible(animate=False)
        await pilot.pause()
        for theme in themes:
            host.theme = theme
            host.set_focus(None)
            await pilot.pause()
            card = button.parent.background_colors[1].rich_color
            _, _, rest = _rendered_cell(screen, button.region.x + 1, button.region.y)
            button.focus()
            await pilot.pause()
            _, _, focused = _rendered_cell(screen, button.region.x + 1, button.region.y)
            assert _wcag_ratio(focused, card) >= _wcag_ratio(rest, card), (
                theme,
                rest,
                focused,
                card,
            )


def test_settings_action_button_focus_style_keeps_label_readable():
    css_path = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook/css/features/_settings.tcss"
    )
    css = css_path.read_text()
    match = re.search(
        r"\.settings-action-row Button:focus,\s*#settings-impact-pane Button:focus\s*\{(?P<body>[^}]*)\}",
        css,
        flags=re.DOTALL,
    )

    assert match
    body = match.group("body")
    assert "reverse" not in body
    assert "text-style: bold underline;" in body
    assert "outline: none;" in body


def test_settings_shell_button_focus_does_not_use_heavy_outline():
    css_path = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook/css/features/_settings.tcss"
    )
    css = css_path.read_text()
    match = re.search(
        r"#settings-shell Button:focus,\s*#settings-shell Button:hover:focus\s*\{(?P<body>[^}]*)\}",
        css,
        flags=re.DOTALL,
    )

    assert match
    body = match.group("body")
    assert "outline: none;" in body
    assert "text-style: bold underline;" in body


def test_settings_invalid_compact_fields_keep_focused_text_readable():
    # ADR-161 task 9: the compact-input half of the two invalid-state rules
    # moved (tokenized) to the forms owning sheet; the compact-select half
    # lives in the Settings feature sheet. The contract is identical on both
    # sides, so each owning sheet is checked for its own half.
    css_root = Path(__file__).resolve().parents[2] / "tldw_chatbook/css"
    for sheet_name, selector in (
        (
            "components/_forms.tcss",
            r"\.settings-compact-input\.settings-invalid-input:focus",
        ),
        (
            "features/_settings.tcss",
            r"\.settings-compact-select\.settings-invalid-input:focus",
        ),
    ):
        css = (css_root / sheet_name).read_text()
        match = re.search(
            rf"{selector}\s*\{{(?P<body>[^}}]*)\}}",
            css,
            flags=re.DOTALL,
        )

        assert match, f"{selector} not found in {sheet_name}"
        body = match.group("body")
        assert "color: $ds-text-primary;" in body
        assert "text-opacity: 1;" in body
        # task-1369: the focused invalid field keeps an error-tinted background
        # instead of restyling to the normal surface (the highlight must not be
        # lost exactly while the user edits the field).
        assert "background: $ds-status-error" in body
        assert "$ds-surface-raised" not in body
        assert "outline: none;" in body
        assert "outline: heavy" not in body


@pytest.mark.asyncio
@private_profile_test
async def test_settings_detail_shows_state_banner_and_structured_rows(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        banner = screen.query_one("#settings-category-state-banner")
        detail_rows = list(screen.query(".settings-detail-row"))

        assert "State:" in str(banner.renderable)
        assert banner.has_class("settings-state-banner")
        assert len(detail_rows) >= 5


@pytest.mark.asyncio
@private_profile_test
async def test_settings_long_detail_and_inspector_panes_are_scrollable_containers(
    request,
):
    app = _build_test_app()
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)

        # task-1716: BOTH panes are now fixed-header-over-scroll-body;
        # the scrollable container is the -body child in each.
        assert isinstance(
            screen.query_one("#settings-detail-pane-body"), VerticalScroll
        )
        assert isinstance(
            screen.query_one("#settings-impact-pane-body"), VerticalScroll
        )

        await _open_settings_category(pilot, "#settings-category-providers-models")
        detail_body = screen.query_one("#settings-detail-pane-body", VerticalScroll)
        test_provider = screen.query_one("#settings-test-provider", Button)
        # TASK-33007.6, changed on purpose: with Advanced folded the whole
        # card fits this pane, so open Catalog refresh's 30 provider rows to
        # make the content long enough to scroll.
        catalog = screen.query_one("#settings-advanced-catalog-refresh", Collapsible)
        catalog.collapsed = False
        await pilot.pause()

        assert detail_body.max_scroll_y > 0
        detail_body.scroll_to_widget(
            test_provider,
            animate=False,
            immediate=True,
            top=True,
            force=True,
        )
        assert detail_body.scroll_y > 0


def _assert_field_guide_row_painted(host, widget) -> None:
    """Compositor-honest visibility check (mirrors the sibling helper in
    ``test_console_parallel_runs.py``, task-1140): a widget below a
    scrollable ancestor's fold still reports a ``region``, just one that
    ancestor never actually paints, so a raw ``region.y`` comparison
    cannot tell "below THIS pane's fold" apart from "on screen". This asks
    the compositor what is ACTUALLY drawn at the widget's own top-left
    cell -- the same bar a live terminal renders against.
    """
    region = widget.region
    try:
        hit_widget, _hit_region = host.get_widget_at(region.x + 1, region.y)
    except NoWidget as exc:
        pytest.fail(f"nothing is painted at {widget!r}'s own region {region!r}: {exc}")
    assert hit_widget is widget, (
        f"the compositor paints {hit_widget!r} at {region!r}, not {widget!r} "
        "itself -- it is not actually visible on screen"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_focus_auto_scrolls_to_field_guide(request):
    """Fleet-UX expert review F6 (task-1234): focusing "Max parallel" must
    scroll the Scope Inspector so the Focused field guide's first row
    (Purpose) is actually PAINTED, not merely present somewhere below the
    fold -- live UAT found only "Purpose:" visible with the rest of the
    guide (Consequences/Saved as/Applies) clipped by the pane's own scroll
    fold. Mirrors task-1140's compositor-honest viewport-intersection
    check (`App.get_widget_at`) rather than a raw `region.y` bound: a
    widget below a scrollable ancestor's fold still reports a region, just
    one that ancestor never paints.

    A full-size terminal is used for reliable category-rail navigation
    (a very short terminal breaks `_open_settings_category`'s click
    target); the pane's OWN viewport height is constrained afterward to
    deterministically force the below-the-fold condition regardless of
    terminal size.
    """
    app = _build_test_app()
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)

        pane = screen.query_one("#settings-impact-pane-body", VerticalScroll)
        pane.styles.height = 6
        await pilot.pause()
        # Reset to a known baseline: opening the category already scrolls
        # the pane once (any focus inside a guided category re-triggers
        # the fix, not just the target field) -- force it back to the top
        # so the assertion below proves FOCUSING THE FIELD is what moves
        # it, not residual state from opening the category.
        pane.scroll_to(y=0, animate=False, force=True)
        await pilot.pause()
        assert pane.scroll_y == 0

        field = screen.query_one("#settings-console-max-parallel-runs", Input)
        field.focus()
        # Two hops: one for the DescendantFocus handler's own refresh, one
        # for the scroll's `call_after_refresh` (mirrors the two-hop
        # `_preserve_library_rail_scroll` pattern this fix is modeled on).
        await pilot.pause()
        await pilot.pause()

        guide_row = screen.query_one("#settings-console-behavior-field-guide-0")
        assert pane.max_scroll_y > 0, "test setup: the pane must need scrolling"
        assert pane.scroll_y > 0, "focusing the field must have scrolled the pane"
        _assert_field_guide_row_painted(host, guide_row)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_focus_reveals_full_guide_when_purpose_starts_flush_with_bottom_fold(
    request,
):
    """Qodo PR #1074 finding 2 (task-1230/1234 external review): the F6 fix
    above only ever targeted the guide's FIRST row. ``scroll_to_widget``
    no-ops once its target is already fully inside the viewport, so a
    PRIOR scroll position that already leaves "Purpose" sitting flush with
    the pane's own bottom edge (fully visible, technically) short-circuits
    the whole call -- Consequences/Saved as/Applies (everything after it)
    stay clipped below the fold and NO scroll happens at all. This is
    distinct from the sibling test above, which starts scrolled to the
    very top (nothing of the guide visible yet) rather than with the first
    row already parked at the bottom -- exactly the arrangement Qodo's
    review reported.

    The precondition is built from a direct scroll computation (not a
    guessed constant) so it holds regardless of how the guidance copy
    changes later: it places the FALLBACK guide's row 0 (the content
    showing before "Max parallel" is ever focused) with its bottom edge
    exactly flush with the pane's own bottom edge.

    The pane is sized tall enough to hold the ENTIRE focused guide
    (measured from the real rendered content) so a correct fix has room to
    reveal every row simultaneously -- a too-short pane would make "all
    rows visible" mathematically impossible regardless of the fix, which
    the sibling test above already covers (it only requires the first row,
    deliberately using a too-short pane).

    Must fail against the pre-fix implementation (which only ever scrolls
    to the first row, and only when that row isn't already "in window");
    reverting the ``_scroll_impact_pane_to_field_guide`` change confirms
    this.
    """
    app = _build_test_app()
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 66)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        pane = screen.query_one("#settings-impact-pane-body", VerticalScroll)
        field = screen.query_one("#settings-console-max-parallel-runs", Input)
        # TASK-33007.7, rewritten on purpose: global streaming is an On/Off
        # Select now, not a Checkbox; any other fallback field serves here.
        other_field = screen.query_one("#settings-console-default-streaming", Select)
        # TASK-33007.7 (review M6), rewritten on purpose: the guide is three
        # rows now; "Saved as" moved into the closed "config key" disclosure.
        guide_ids = [f"#settings-console-behavior-field-guide-{i}" for i in range(3)]

        # Measure the REAL (focused) guide's total span first, so the pane
        # can be grown to hold it end to end.
        field.focus()
        await pilot.pause()
        await pilot.pause()
        first_measured = screen.query_one(guide_ids[0])
        last_measured = screen.query_one(guide_ids[-1])
        guide_span = (
            last_measured.virtual_region.y + last_measured.virtual_region.height
        ) - first_measured.virtual_region.y

        # Switch back to the FALLBACK guide and measure where its row 0 sits.
        # The pane height must satisfy TWO constraints: tall enough that the
        # interior viewport holds the whole focused guide, yet no taller
        # than row 0's virtual bottom edge -- otherwise the flush-with-bottom
        # precondition below is geometrically unachievable (the +8 pad alone
        # proved too tall once density CSS changed the guide's wrap).
        other_field.focus()
        await pilot.pause()
        await pilot.pause()
        fallback_row0 = screen.query_one(guide_ids[0])
        fallback_row0_bottom = (
            fallback_row0.virtual_region.y + fallback_row0.virtual_region.height
        )
        # +8, not the guide's span alone: `scrollable_content_region` (the
        # interior window scrolling actually targets) is smaller than
        # `styles.height` by the pane's own border + padding overhead
        # (2 + 2 rows here) -- pad past that so the interior window itself
        # ends up taller than the guide, not just the outer style value.
        pane.styles.height = min(guide_span + 8, fallback_row0_bottom)
        await pilot.pause()
        viewport_height = pane.scrollable_content_region.height
        assert viewport_height >= guide_span, (
            "test setup: the pane's interior viewport must be tall enough "
            f"to hold the whole guide (viewport={viewport_height}, "
            f"guide_span={guide_span})"
        )

        # Reset scroll to a known baseline.
        pane.scroll_to(y=0, animate=False, force=True)
        await pilot.pause()

        fallback_row0 = screen.query_one(guide_ids[0])
        target_scroll_y = max(
            0,
            fallback_row0.virtual_region.y
            + fallback_row0.virtual_region.height
            - viewport_height,
        )
        pane.scroll_to(y=target_scroll_y, animate=False, force=True)
        await pilot.pause()

        # Precondition: row 0 ("Purpose", fallback text) is fully painted,
        # flush with the pane's own INTERIOR bottom edge -- the setup must
        # actually need scrolling, or this test proves nothing.
        assert pane.max_scroll_y > 0, "test setup: the pane must need scrolling"
        _assert_field_guide_row_painted(host, fallback_row0)
        interior_bottom = pane.scrollable_content_region.bottom
        assert fallback_row0.region.bottom == interior_bottom, (
            "test setup: row 0 must start flush with the viewport's "
            f"interior bottom edge, got row0={fallback_row0.region!r} "
            f"interior_bottom={interior_bottom!r}"
        )

        # Trigger: focusing "Max parallel runs" swaps the guide's CONTENT
        # in place (same 3 ids) to the real Purpose/Consequences/Applies
        # text and must re-scroll to reveal all of it.
        field.focus()
        await pilot.pause()
        await pilot.pause()

        for guide_id in guide_ids:
            _assert_field_guide_row_painted(host, screen.query_one(guide_id))


@pytest.mark.asyncio
@private_profile_test
async def test_settings_inspector_uses_category_specific_guidance(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-storage")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert (
            "Affected config: config file path, local database paths, media storage roots"
            in text
        )
        assert (
            "Recovery: Validate paths, save the config-only change, then restart Chatbook "
            "to activate new storage defaults."
        ) in text
        assert "MCP and tool-control settings live under MCP" not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_inspector_boundary_is_structured_without_duplicate_copy(
    request,
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        boundary = "Boundary: save is blocked until the exact current text validates"
        assert str(screen.query_one("#settings-boundary-note").renderable) == boundary
        assert text.count(boundary) == 1


@pytest.mark.asyncio
@private_profile_test
async def test_settings_tab_focus_and_enter_select_categories(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await pilot.press("tab")
        await pilot.press("down")
        await pilot.press("enter")
        screen = _active_destination_screen(host)

        assert "Providers & Models" in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_keyboard_category_focus_survives_selection_recompose(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await pilot.press("tab")
        await pilot.press("down")
        await pilot.press("enter")
        await pilot.press("down")
        await pilot.press("enter")
        screen = _active_destination_screen(host)

        assert "Appearance" in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_jk_category_navigation_is_rail_scoped(request):
    """task-1373 arms j/k without first focusing a category button; task-32944
    narrows it: from the rail or from no focus, never from the detail pane
    (j on a Theme-editor Tree/swatch/button used to yank focus to the rail)."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        pilot.app.set_focus(None)
        await pilot.pause()

        await pilot.press("j")
        focused = pilot.app.focused

        assert isinstance(focused, Button)
        assert focused.has_class("settings-category-button")
        assert focused.id != "settings-category-overview"

        await pilot.press("k")
        focused = pilot.app.focused

        assert isinstance(focused, Button)
        assert focused.id == "settings-category-overview"

        open_theme = screen.query_one("#settings-open-appearance", Button)
        open_theme.focus()
        await pilot.pause()

        await pilot.press("j")
        await pilot.press("k")

        assert open_theme.has_focus


@pytest.mark.asyncio
@private_profile_test
async def test_settings_jk_leaves_theme_editor_focus_alone(request):
    """task-32944: j/k on an editor control or a preset swatch stays in the
    editor (TASK-32948 PR 2: the theme Tree moved to the picker; the Dark
    checkbox stands in as the non-text control)."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-theme")
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-theme-editor", timeout=8.0)
        for _ in range(6):
            await pilot.pause()
        editor = await open_theme_editor(host, pilot)
        for selector in ("#settings-theme-dark-mode", ".color-preset-swatch"):
            target = editor.query(selector).first()
            target.focus()
            await pilot.pause()

            await pilot.press("j")
            await pilot.press("k")
            focused = pilot.app.focused

            assert not (
                isinstance(focused, Button)
                and focused.has_class("settings-category-button")
            ), selector
            assert focused is not None and editor in focused.ancestors_with_self


@pytest.mark.asyncio
@private_profile_test
async def test_settings_f6_cycles_rail_detail_inspector(request):
    """task-32943: the footer's F6 'next pane' works on Settings (it toasted
    'No workbench pane focus target is available'); shift+F6 reverses."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)
        rail = screen.query_one("#settings-category-pane")
        detail = screen.query_one("#settings-detail-pane")
        inspector = screen.query_one("#settings-impact-pane")
        screen.query_one("#settings-category-appearance", Button).focus()
        await pilot.pause()

        def pane_of_focus():
            focused = pilot.app.focused
            for pane in (rail, detail, inspector):
                if focused is not None and pane in focused.ancestors_with_self:
                    return pane
            return None

        # F6 is the app-global binding (app.py) delegating to this action;
        # the harness app has no such binding, so call the delegate directly.
        seen = [pane_of_focus()]
        for _ in range(3):
            screen.action_focus_next_workbench_pane()
            await pilot.pause()
            seen.append(pane_of_focus())
        assert seen[0] is rail
        assert seen[1] is detail
        assert seen[-1] is rail
        assert None not in seen

        await pilot.press("shift+f6")
        await pilot.pause()
        assert pane_of_focus() is seen[-2]
        # Landing on the rail focuses the active category, not the filter box.
        await pilot.press("shift+f6")
        await pilot.pause()
        if pane_of_focus() is detail:
            await pilot.press("shift+f6")
            await pilot.pause()
        assert pilot.app.focused.id == "settings-category-appearance"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_jk_never_steals_keys_from_text_input(request):
    """task-1373: printable keys stay typed when a text input has focus."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        search = screen.query_one("#settings-category-search", Input)
        search.focus()
        await pilot.pause()

        await pilot.press("j")
        await pilot.press("k")

        assert search.has_focus
        assert search.value == "jk"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_jk_never_steals_keys_from_select(request):
    """task-1373: j/k does not move category focus from a Select or its overlay."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-appearance")
        screen = _active_destination_screen(host)
        theme_select = screen.query_one("#settings-appearance-density", Select)
        theme_select.focus()
        await pilot.pause()

        assert theme_select.has_focus

        await pilot.press("j")

        assert theme_select.has_focus

        # The open overlay type-searches on printable keys; j/k must not
        # move category focus behind it either.
        await pilot.press("enter")
        await pilot.pause()

        assert theme_select.expanded

        await pilot.press("j")
        focused = pilot.app.focused

        assert theme_select.expanded
        assert not (
            isinstance(focused, Button)
            and focused.has_class("settings-category-button")
        )

        await pilot.press("escape")


@pytest.mark.asyncio
@private_profile_test
async def test_settings_focus_surfaces_tooltip_in_focus_help_line(request):
    """task-2835: keyboard focus mirrors the control's hover-only tooltip."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        help_line = screen.query_one("#settings-focus-help", Static)

        await pilot.press("tab")  # screen on_key focuses the Overview category
        await pilot.pause()
        focused = pilot.app.focused

        assert isinstance(focused, Button)
        assert focused.id == "settings-category-overview"
        assert str(help_line.renderable) == str(focused.tooltip)
        assert str(help_line.renderable).strip() != ""

        await pilot.press("j")  # next category button, new tooltip
        await pilot.pause()
        focused = pilot.app.focused

        assert isinstance(focused, Button)
        assert str(help_line.renderable) == str(focused.tooltip)

        search = screen.query_one("#settings-category-search", Input)
        search.focus()  # no tooltip: the line clears instead of going stale
        await pilot.pause()

        assert str(help_line.renderable) == ""


@pytest.mark.asyncio
@private_profile_test
async def test_settings_focus_help_line_never_describes_the_nav_bar(request):
    """#3057 capture finding 19 (05a, 08c): the line under the panes read
    Home's description, "Open dashboard, notifications, and active work.".
    Not a hover: Esc releases field focus, and when Settings resumes with
    nothing focused (a dialog closing, F4 back from another screen) Textual's
    auto-focus parks focus on the nav bar's first button, whose tooltip the
    focus-help line then mirrored. The line describes Settings' own controls
    only; Settings' Tab already treats a nav button as nothing focused.

    TASK-33007.11 (rewritten on purpose): the resume no longer parks focus on
    Home at all, so the bar is focused by hand to keep the help-line pin."""
    from textual.screen import ModalScreen

    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        help_line = screen.query_one("#settings-focus-help", Static)
        home = screen.query_one("#nav-home")

        screen.set_focus(None)
        await pilot.pause()
        await host.push_screen(ModalScreen())
        await pilot.pause()
        host.pop_screen()
        await pilot.pause()
        await pilot.pause()

        assert screen.focused is None  # released focus stays released
        assert str(help_line.renderable) == ""
        home.focus()  # the bar can still take focus another way
        await pilot.pause()
        assert screen.focused is home
        assert str(home.tooltip).strip()
        assert str(help_line.renderable) == ""

        await pilot.press("tab")  # Settings' own Tab still leaves the bar
        await pilot.pause()
        assert pilot.app.focused.id == "settings-category-overview"
        assert str(help_line.renderable) == str(pilot.app.focused.tooltip)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_category_rail_renders_no_hidden_status_rows(request):
    """task-1377: the dead per-category Status: rows are gone from the rail."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        assert not screen.query(".settings-category-status-hidden")
        rail = screen.query_one("#settings-category-list")
        hidden_status_rows = [
            child
            for child in rail.query(Static)
            if str(child.id or "").startswith("settings-category-")
            and str(child.id or "").endswith("-status")
        ]
        assert hidden_status_rows == []


@pytest.mark.asyncio
@private_profile_test
async def test_settings_category_search_filters_and_enter_opens_first_match(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-category-search")

        await pilot.press("/")
        await _wait_for_settings_search_focus(screen, pilot)
        search = screen.query_one("#settings-category-search", Input)

        assert search.has_focus

        await pilot.press(*"priv")
        await _wait_for_settings_text(
            screen,
            pilot,
            "Filter: priv | 3 matches | Enter opens Privacy & Security",
        )

        assert screen.query_one("#settings-category-privacy-security").display
        assert not screen.query_one("#settings-category-providers-models").display

        await pilot.press("enter")
        await _wait_for_settings_text(screen, pilot, "Privacy posture")

        assert screen.active_category == SettingsCategoryId.PRIVACY_SECURITY.value
        assert "Privacy & Security" in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_category_search_reports_ranked_matches_and_enter_target(
    request,
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-category-search")
        await pilot.press("/")
        await _wait_for_settings_search_focus(screen, pilot)

        await pilot.press(*"priv")
        await _wait_for_settings_text(
            screen,
            pilot,
            "Filter: priv | 3 matches | Enter opens Privacy & Security",
        )

        visible_text = _visible_text(screen)
        assert (
            "Filter: priv | 3 matches | Enter opens Privacy & Security" in visible_text
        )
        assert screen._filtered_category_values() == [
            SettingsCategoryId.PRIVACY_SECURITY.value,
            SettingsCategoryId.OVERVIEW.value,
            SettingsCategoryId.PERSONAL_CONTEXT.value,
        ]
        assert screen.query_one("#settings-category-privacy-security").has_class(
            "settings-primary-search-match"
        )
        assert screen.query_one("#settings-category-overview").has_class(
            "settings-secondary-search-match"
        )
        # My Profile (6c52a2b4b2) is the third: "privacy controls".
        assert screen.query_one("#settings-category-personal-context").has_class(
            "settings-secondary-search-match"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_category_search_uses_plain_standard_input_widgets(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        screen = _active_destination_screen(host)

        search = screen.query_one("#settings-category-search", Input)
        # task-1584: SettingsCategorySearchInput is a plain Input whose only
        # deviation is the "/" re-arm interception -- still no suggester,
        # markup, or custom rendering.
        assert type(search) is settings_screen_module.SettingsCategorySearchInput
        assert type(search).__mro__[1] is Input
        assert not screen.query_one(
            "#settings-category-search-status", Static
        )._render_markup
        assert not screen.query_one(
            "#settings-category-search-empty", Static
        )._render_markup


@pytest.mark.asyncio
@private_profile_test
def test_settings_category_search_normalizes_oversized_control_input(request):
    screen = SettingsScreen(_build_test_app())

    normalized = screen._sanitize_category_search_query("[" + ("x" * 120) + "\x00")

    assert len(normalized) == 80
    assert normalized == "[" + ("x" * 79)
    assert "\x00" not in normalized


@pytest.mark.asyncio
@private_profile_test
def test_settings_state_round_trip_preserves_active_work_without_aliasing(request):
    original = SettingsScreen(_build_test_app())
    original.active_category = SettingsCategoryId.CONSOLE_BEHAVIOR.value
    original.category_search_query = "console"
    draft = SettingsDraft(category=SettingsCategoryId.CONSOLE_BEHAVIOR)
    draft.set_value(
        "console_background_effects",
        {"effects": ["none"]},
        {"effects": ["stars"]},
    )
    original._settings_drafts[SettingsCategoryId.CONSOLE_BEHAVIOR] = draft

    state = original.save_state()
    restored = SettingsScreen(_build_test_app())
    restored.restore_state(state)

    assert restored.active_category == SettingsCategoryId.CONSOLE_BEHAVIOR.value
    assert restored.category_search_query == "console"
    restored_draft = restored._settings_drafts[SettingsCategoryId.CONSOLE_BEHAVIOR]
    assert restored_draft == draft
    assert restored_draft is not draft
    assert restored_draft.values is not draft.values
    assert state["settings_drafts"][SettingsCategoryId.CONSOLE_BEHAVIOR] is not draft

    restored_draft.values["console_background_effects"]["effects"].append("rain")
    assert draft.values["console_background_effects"] == {"effects": ["stars"]}
    assert state["settings_drafts"][SettingsCategoryId.CONSOLE_BEHAVIOR].values[
        "console_background_effects"
    ] == {"effects": ["stars"]}


@pytest.mark.parametrize(
    "malformed_state",
    (
        None,
        [],
        {
            "active_category": "not-a-category",
            "category_search_query": object(),
            "settings_drafts": {"console-behavior": object()},
        },
        {
            "settings_drafts": {
                SettingsCategoryId.CONSOLE_BEHAVIOR: SettingsDraft(
                    category=SettingsCategoryId.CONSOLE_BEHAVIOR,
                    originals=[],
                    values=[],
                )
            }
        },
    ),
)
@pytest.mark.asyncio
@private_profile_test
def test_settings_restore_state_ignores_malformed_values(request, malformed_state):
    screen = SettingsScreen(_build_test_app())

    screen.restore_state(malformed_state)
    saved_state = screen.save_state()

    assert screen.active_category == SettingsCategoryId.OVERVIEW.value
    assert screen.category_search_query == ""
    assert screen._settings_drafts == {}
    assert isinstance(saved_state, dict)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_category_search_escape_clears_filter(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-category-search")

        await pilot.press("/")
        await _wait_for_settings_search_focus(screen, pilot)

        await pilot.press(*"zzz")
        await _wait_for_settings_text(
            screen, pilot, "No Settings categories match: zzz"
        )

        assert "No Settings categories match" in _visible_text(screen)
        assert not any(
            button.display for button in screen.query(".settings-category-button")
        )

        await pilot.press("escape")
        await pilot.pause()

        search = screen.query_one("#settings-category-search", Input)
        assert search.value == ""
        # Clearing the filter restores the collapsed Domain Defaults group:
        # only non-domain categories are visible until the group is expanded.
        expected_visible = sum(
            1
            for summary in screen._category_summaries()
            if summary.category
            not in settings_screen_module.DOMAIN_SETTINGS_CATEGORY_IDS
        )
        assert (
            sum(
                1
                for button in screen.query(".settings-category-button")
                if button.display
            )
            == expected_visible
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_domain_defaults_group_toggle_expands_and_collapses(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _settle_settings_mount_storm(pilot)

        domain_values = {
            category.value
            for category in settings_screen_module.DOMAIN_SETTINGS_CATEGORY_IDS
        }

        def visible_domain_buttons() -> list[Button]:
            return [
                button
                for button in screen.query(".settings-category-button")
                if button.id
                and button.id.removeprefix("settings-category-") in domain_values
                and button.display
            ]

        assert not visible_domain_buttons()

        # press() instead of pilot.click: hit-testing is unreliable in the
        # unstyled harness near the viewport edge; the toggle handler is what
        # is under test here.
        toggle = screen.query_one("#settings-category-group-domain-defaults", Button)
        toggle.press()
        await pilot.pause()
        assert len(visible_domain_buttons()) == len(domain_values)
        assert "▾" in str(toggle.label)

        toggle.press()
        await pilot.pause()
        assert not visible_domain_buttons()


@pytest.mark.asyncio
@private_profile_test
async def test_settings_domain_group_expands_when_restored_to_domain_category(request):
    app = _build_test_app()
    host = DestinationHarness(
        app, "settings", restored_state={"active_category": "personas"}
    )

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _settle_settings_mount_storm(pilot)

        button = screen.query_one("#settings-category-personas", Button)
        assert button.display
        assert screen.active_category == SettingsCategoryId.PERSONAS.value


@pytest.mark.asyncio
@private_profile_test
async def test_settings_category_search_reveals_domain_matches(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _settle_settings_mount_storm(pilot)

        personas_button = screen.query_one("#settings-category-personas", Button)
        assert not personas_button.display

        await pilot.press("/")
        await _wait_for_settings_search_focus(screen, pilot)
        await pilot.press(*"personas")
        await pilot.pause()
        assert personas_button.display
        # The indicator reflects the search-forced expansion (Qodo PR #1310).
        toggle = screen.query_one("#settings-category-group-domain-defaults", Button)
        assert "▾" in str(toggle.label)

        search = screen.query_one("#settings-category-search", Input)
        search.value = ""
        await pilot.pause()
        assert not personas_button.display


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_paste_summary_updates_after_toggle(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["console"] = {"collapse_large_pastes": True}
    # TASK-1310: 1df0c4cb4 ("reconcile privacy lifecycle eval and packaging
    # hardening") removed settings_screen's import of the per-key
    # save_setting_to_cli_config helper; the Console Behavior category now
    # saves exclusively through settings_config_adapter's batched
    # save_settings_to_cli_config (see test_settings_console_behavior_uses_batched_save_adapter).
    monkeypatch.setattr(
        "tldw_chatbook.UI.Settings_Modules.settings_config_adapter.save_settings_to_cli_config",
        lambda *_args, **_kwargs: True,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        await _click_scrolled_settings_checkbox(
            screen, pilot, "#settings-console-collapse-large-pastes-toggle"
        )
        await _open_settings_category(pilot, "#settings-category-overview")
        screen = _active_destination_screen(host)

        await _wait_for_settings_text(
            screen,
            pilot,
            "Console paste collapse: Disabled: collapse large pastes",
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_paste_toggle_keeps_keyboard_focus_after_refresh(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["console"] = {"collapse_large_pastes": True}
    # TASK-1310: 1df0c4cb4 ("reconcile privacy lifecycle eval and packaging
    # hardening") removed settings_screen's import of the per-key
    # save_setting_to_cli_config helper; the Console Behavior category now
    # saves exclusively through settings_config_adapter's batched
    # save_settings_to_cli_config (see test_settings_console_behavior_uses_batched_save_adapter).
    monkeypatch.setattr(
        "tldw_chatbook.UI.Settings_Modules.settings_config_adapter.save_settings_to_cli_config",
        lambda *_args, **_kwargs: True,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        toggle = screen.query_one("#settings-console-collapse-large-pastes-toggle")
        toggle.focus()

        await pilot.press("enter")
        await pilot.pause()
        assert host.focused is toggle
        assert toggle.value is False
        assert "Unsaved" in _visible_text(screen)

        await pilot.press("enter")
        await pilot.pause()

        assert host.focused is toggle
        assert toggle.value is True
        assert "No unsaved changes" in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_clean_state_does_not_show_staged_feedback(
    request,
):
    app = _build_test_app()
    app.app_config["console"] = {"collapse_large_pastes": True}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "No unsaved changes" in text
        assert "Console behavior settings staged." not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_default_undo_does_not_show_staged_feedback(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"temperature": 0.7}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        temperature = screen.query_one("#settings-console-default-temperature", Input)

        temperature.value = "0.8"
        screen.handle_console_default_temperature_changed(
            Input.Changed(temperature, temperature.value)
        )
        assert "Unsaved" in _visible_text(screen)

        temperature.value = "0.7"
        screen.handle_console_default_temperature_changed(
            Input.Changed(temperature, temperature.value)
        )
        text = _visible_text(screen)

        assert "No unsaved changes" in text
        assert "Console behavior settings staged." not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_clean_staged_feedback_shows_workbench_warning(
    request,
):
    app = _build_test_app()
    app.app_config["console"] = {
        "background_effects": {
            "enabled": True,
            "effect": "matrix",
            "scope": "workbench",
            "intensity": "low",
            "fps": 6,
        }
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        screen._console_behavior_result = "Console behavior settings staged."
        screen._set_static_text(
            "#settings-console-behavior-result",
            screen._console_behavior_result_text(),
        )
        text = _visible_text(screen)

        assert "No unsaved changes" in text
        assert (
            "Workbench scope is not available in this build; using Transcript scope."
            in text
        )
        assert "Console behavior settings staged." not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_stages_save_and_revert(request, monkeypatch):
    app = _build_test_app()
    app.app_config["console"] = {"collapse_large_pastes": True}
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        await _click_scrolled_settings_checkbox(
            screen, pilot, "#settings-console-collapse-large-pastes-toggle"
        )

        assert "Unsaved" in _visible_text(screen)
        assert app.app_config["console"]["collapse_large_pastes"] is True

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Console behavior settings saved.")

    assert saved == [{"console": {"collapse_large_pastes": False}}]
    assert app.app_config["console"]["collapse_large_pastes"] is False


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_saves_paste_threshold(request, monkeypatch):
    app = _build_test_app()
    app.app_config["console"] = {
        "collapse_large_pastes": True,
        "paste_collapse_threshold": 50,
    }
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        threshold = screen.query_one(
            "#settings-console-paste-collapse-threshold", Input
        )

        assert threshold.restrict == r"^[0-9]*$"
        threshold.value = "120"
        screen.handle_console_paste_threshold_changed(
            Input.Changed(threshold, threshold.value)
        )
        assert "Unsaved" in _visible_text(screen)

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Console behavior settings saved.")

    assert saved == [{"console": {"paste_collapse_threshold": 120}}]
    assert app.app_config["console"]["paste_collapse_threshold"] == 120


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_saves_max_parallel_runs(request, monkeypatch):
    app = _build_test_app()
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        field = screen.query_one("#settings-console-max-parallel-runs", Input)

        assert field.restrict == r"^[0-9]*$"
        assert field.value == "3"

        field.value = "0"
        screen.handle_console_max_parallel_runs_changed(
            Input.Changed(field, field.value)
        )
        await pilot.click("#settings-save-category")
        # A pump between clicks on the same Button is required here: without
        # it, the Button's own "-active" press-state class (and internal
        # timer that clears it) never settles before the second click lands,
        # and the second Button.Pressed is silently dropped.
        await pilot.pause(0.5)
        assert (
            "Max parallel agent runs must be an integer of at least 1."
            in _visible_text(screen)
        )
        assert saved == []

        field.value = "12"
        screen.handle_console_max_parallel_runs_changed(
            Input.Changed(field, field.value)
        )
        assert "Unsaved" in _visible_text(screen)

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Console behavior settings saved.")

    assert saved == [{"console": {"max_parallel_runs": 12}}]
    assert app.app_config["console"]["max_parallel_runs"] == 12


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_rejects_invalid_tool_result_display_chars(
    request,
    monkeypatch,
):
    """Review finding G (PR #1082, ruling DECLINE the bespoke-Pydantic ask):
    ``_normalise_tool_result_display_chars`` already validates through
    ``validate_number_range`` -- the same shared helper every other
    Console Behavior numeric field uses (see
    ``test_settings_console_behavior_saves_max_parallel_runs`` for the
    sibling field this mirrors). This confirms, rather than assumes, that
    an out-of-range value, a non-numeric value, and an empty value each
    produce the existing user-facing error on Save and leave the stored
    setting untouched -- exactly what a bespoke per-field Pydantic model
    would also have to guarantee, without the inconsistency of one field
    validating differently from its siblings.
    """
    app = _build_test_app()
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        field = screen.query_one("#settings-console-tool-result-display-chars", Input)

        assert field.restrict == r"^[0-9]*$"
        assert field.value == "160"  # DEFAULT_CONSOLE_TOOL_RESULT_DISPLAY_CHARS

        # "Untouched" has to be measured, not inferred from absence: the
        # test config is the real sandbox config now (task-15270), and the
        # shipped template already carries `[console]
        # tool_result_display_chars`, so the key is present before any save.
        stored_before = app.app_config.get("console", {}).get(
            "tool_result_display_chars"
        )

        # Out of range (MAX_CONSOLE_TOOL_RESULT_DISPLAY_CHARS is 2000).
        field.value = "999999"
        screen.handle_console_tool_result_display_chars_changed(
            Input.Changed(field, field.value)
        )
        await pilot.click("#settings-save-category")
        await pilot.pause(0.5)
        assert "Tool result display cap must be between 20 and 2000." in _visible_text(
            screen
        )
        assert saved == []
        assert (
            app.app_config.get("console", {}).get("tool_result_display_chars")
            == stored_before
        )

        # Non-numeric (bypasses the Input's own `restrict` -- e.g. a paste
        # or a programmatic set -- so the handler's own guard is what's
        # actually under test here).
        field.value = "abc"
        screen.handle_console_tool_result_display_chars_changed(
            Input.Changed(field, field.value)
        )
        await pilot.click("#settings-save-category")
        await pilot.pause(0.5)
        assert "Tool result display cap must be a whole number." in _visible_text(
            screen
        )
        assert saved == []
        assert (
            app.app_config.get("console", {}).get("tool_result_display_chars")
            == stored_before
        )

        # Empty.
        field.value = ""
        screen.handle_console_tool_result_display_chars_changed(
            Input.Changed(field, field.value)
        )
        await pilot.click("#settings-save-category")
        await pilot.pause(0.5)
        assert "Tool result display cap must be a whole number." in _visible_text(
            screen
        )
        assert saved == []
        assert (
            app.app_config.get("console", {}).get("tool_result_display_chars")
            == stored_before
        )

        # A valid value still saves normally after the rejected attempts.
        field.value = "500"
        screen.handle_console_tool_result_display_chars_changed(
            Input.Changed(field, field.value)
        )
        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Console behavior settings saved.")

    assert saved == [{"console": {"tool_result_display_chars": 500}}]
    assert app.app_config["console"]["tool_result_display_chars"] == 500


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_renders_global_default_controls(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "user_display_name": "Rowan",
        "streaming": False,
        "temperature": 0.33,
        "top_p": 0.81,
        "min_p": 0.04,
        "top_k": 42,
        "max_tokens": 2048,
        "seed": 123,
        "presence_penalty": 0.2,
        "frequency_penalty": 0.3,
        "reasoning_effort": "high",
        "reasoning_summary": "auto",
        "verbosity": "medium",
        "thinking_effort": "low",
        "thinking_budget_tokens": 4096,
    }
    app.app_config["console"] = {
        "collapse_large_pastes": True,
        "paste_collapse_threshold": 50,
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)

        assert (
            screen.query_one("#settings-console-default-user-display-name", Input).value
            == "Rowan"
        )
        # TASK-33007.7, rewritten on purpose: the On/Off Select shows "false".
        assert (
            screen.query_one("#settings-console-default-streaming", Select).value
            == "false"
        )
        assert (
            screen.query_one("#settings-console-default-temperature", Input).value
            == "0.33"
        )
        assert (
            screen.query_one("#settings-console-default-top-p", Input).value == "0.81"
        )
        assert (
            screen.query_one("#settings-console-default-min-p", Input).value == "0.04"
        )
        assert screen.query_one("#settings-console-default-top-k", Input).value == "42"
        assert (
            screen.query_one("#settings-console-default-max-tokens", Input).value
            == "2048"
        )
        assert screen.query_one("#settings-console-default-seed", Input).value == "123"
        assert (
            screen.query_one("#settings-console-default-presence-penalty", Input).value
            == "0.2"
        )
        assert (
            screen.query_one("#settings-console-default-frequency-penalty", Input).value
            == "0.3"
        )
        assert (
            screen.query_one("#settings-console-default-reasoning-effort", Select).value
            == "high"
        )
        assert (
            screen.query_one(
                "#settings-console-default-reasoning-summary", Select
            ).value
            == "auto"
        )
        assert (
            screen.query_one("#settings-console-default-verbosity", Select).value
            == "medium"
        )
        assert (
            screen.query_one("#settings-console-default-thinking-effort", Select).value
            == "low"
        )
        assert (
            screen.query_one(
                "#settings-console-default-thinking-budget-tokens", Input
            ).value
            == "4096"
        )
        assert (
            screen.query_one("#settings-console-paste-collapse-threshold", Input).value
            == "50"
        )
        text = _visible_text(screen)
        # Captures review note 10, rewritten on purpose: "Default chat
        # display name" did not fit the 24-cell label column.
        assert "Chat display name" in text
        assert (
            "Used for your speaker label. Character chats also use it for trusted "
            "{{user}} templates."
        ) in text
        assert (
            "Used when no provider+model profile or active Console session overrides them."
            in text
        )
        # TASK-33007.7, rewritten on purpose: the raw streaming-key line left
        # the card; the Inspector's closed "config key" disclosure holds it.
        assert "enable_streaming" not in " ".join(
            str(static.renderable)
            for static in screen.query_one("#settings-detail-pane-body").query(Static)
        )
        disclosure = screen.query_one(
            "#settings-console-behavior-config-key", Collapsible
        )
        assert disclosure.collapsed is True
        assert "enable_streaming is read only when streaming is absent" in str(
            disclosure.query_one(
                "#settings-console-streaming-compatibility", Static
            ).renderable
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_renders_background_effect_controls(request):
    app = _build_test_app()
    app.app_config["console"] = {
        "background_effects": {
            "enabled": False,
            "effect": "none",
            "scope": "transcript",
            "intensity": "low",
            "fps": 6,
        }
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)

        assert screen.query_one("#settings-console-background-effect-enabled", Checkbox)
        assert screen.query_one("#settings-console-background-effect-type", Select)
        assert screen.query_one("#settings-console-background-effect-scope", Select)
        assert screen.query_one("#settings-console-background-effect-intensity", Select)
        assert screen.query_one("#settings-console-background-effect-fps", Input)
        assert "Transcript (recommended)" in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
def test_settings_console_behavior_owns_background_effect_settings(request):
    app = _build_test_app()
    screen = SettingsScreen(app)
    ownership = screen._ownership_record(SettingsCategoryId.CONSOLE_BEHAVIOR)

    assert "console.background_effects.*" in ownership.owns_config_sections


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_background_effects_save_nested_config(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["console"] = {
        "collapse_large_pastes": True,
        "background_effects": {
            "enabled": False,
            "effect": "none",
            "scope": "transcript",
            "intensity": "low",
            "fps": 6,
        },
    }
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        enabled = screen.query_one(
            "#settings-console-background-effect-enabled", Checkbox
        )
        effect = screen.query_one("#settings-console-background-effect-type", Select)
        fps = screen.query_one("#settings-console-background-effect-fps", Input)

        enabled.value = True
        effect.value = "matrix"
        fps.value = "10"
        screen.handle_console_background_effect_fps_changed(
            Input.Changed(fps, fps.value)
        )

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Console behavior settings saved.")

    assert saved == [
        {
            "console": {
                "background_effects": {
                    "enabled": True,
                    "effect": "matrix",
                    "scope": "transcript",
                    "intensity": "low",
                    "fps": 10,
                }
            }
        }
    ]
    assert app.app_config["console"]["background_effects"]["enabled"] is True
    assert app.app_config["console"]["background_effects"]["effect"] == "matrix"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_background_fps_rejects_out_of_range_save(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["console"] = {
        "background_effects": {
            "enabled": True,
            "effect": "rain",
            "scope": "transcript",
            "intensity": "low",
            "fps": 6,
        },
    }
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.CONSOLE_BEHAVIOR,
            selector="#settings-console-background-effect-fps",
        )
        fps = screen.query_one("#settings-console-background-effect-fps", Input)

        fps.value = "610"
        screen.handle_console_background_effect_fps_changed(
            Input.Changed(fps, fps.value)
        )

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(
            screen,
            pilot,
            "Frame rate must be a whole number between 1 and 12.",
        )

        assert "Unsaved changes" in _visible_text(screen)

    assert saved == []
    assert app.app_config["console"]["background_effects"]["fps"] == 6


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_background_workbench_scope_falls_back_to_transcript(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["console"] = {
        "background_effects": {
            "enabled": True,
            "effect": "rain",
            "scope": "transcript",
            "intensity": "low",
            "fps": 6,
        }
    }
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        scope = screen.query_one("#settings-console-background-effect-scope", Select)

        scope.value = "workbench"
        screen.handle_console_background_effect_scope_changed(
            Select.Changed(scope, scope.value)
        )

        await _wait_for_settings_text(
            screen,
            pilot,
            "Workbench scope is not available in this build; using Transcript scope.",
        )
        assert scope.value == "transcript"

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Console behavior settings saved.")

    assert saved[0]["console"]["background_effects"]["scope"] == "transcript"
    assert app.app_config["console"]["background_effects"]["scope"] == "transcript"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_background_workbench_loaded_scope_save_shows_fallback(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["console"] = {
        "background_effects": {
            "enabled": True,
            "effect": "rain",
            "scope": "workbench",
            "intensity": "low",
            "fps": 6,
        }
    }
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        fps = screen.query_one("#settings-console-background-effect-fps", Input)

        fps.value = "10"
        screen.handle_console_background_effect_fps_changed(
            Input.Changed(fps, fps.value)
        )

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(
            screen,
            pilot,
            "Workbench scope is not available in this build; using Transcript scope.",
        )

    assert saved[0]["console"]["background_effects"]["scope"] == "transcript"
    assert app.app_config["console"]["background_effects"]["scope"] == "transcript"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_background_workbench_loaded_scope_unrelated_save_falls_back(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["console"] = {
        "paste_collapse_threshold": 50,
        "background_effects": {
            "enabled": True,
            "effect": "rain",
            "scope": "workbench",
            "intensity": "low",
            "fps": 6,
        },
    }
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        threshold = screen.query_one(
            "#settings-console-paste-collapse-threshold", Input
        )

        threshold.value = "120"
        screen.handle_console_paste_threshold_changed(
            Input.Changed(threshold, threshold.value)
        )

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(
            screen,
            pilot,
            "Workbench scope is not available in this build; using Transcript scope.",
        )

    assert saved[0]["console"]["paste_collapse_threshold"] == 120
    assert saved[0]["console"]["background_effects"]["scope"] == "transcript"
    assert app.app_config["console"]["paste_collapse_threshold"] == 120
    assert app.app_config["console"]["background_effects"]["scope"] == "transcript"


@pytest.mark.asyncio
@private_profile_test
def test_settings_console_background_workbench_raw_scope_unrelated_save_includes_fallback(
    request,
):
    app = _build_test_app()
    app.app_config["console"] = {
        "paste_collapse_threshold": 50,
        "background_effects": {
            "enabled": True,
            "effect": "rain",
            "scope": "workbench",
            "intensity": "low",
            "fps": 6,
        },
    }
    screen = SettingsScreen(app)
    screen.active_category = SettingsCategoryId.CONSOLE_BEHAVIOR.value
    draft = SettingsDraft(category=SettingsCategoryId.CONSOLE_BEHAVIOR)
    draft.set_value("paste_collapse_threshold", 50, 120)
    screen._settings_drafts[SettingsCategoryId.CONSOLE_BEHAVIOR] = draft
    saved_args = []

    def fake_worker(
        console_values,
        chat_default_values,
        workbench_scope_fallback=False,
        agents_values=None,
        submitted=None,
    ):
        saved_args.append(
            (console_values, chat_default_values, workbench_scope_fallback)
        )

    screen._settings_save_console_behavior_worker = fake_worker

    screen.action_settings_save_category()

    console_values, chat_default_values, workbench_scope_fallback = saved_args[0]
    assert chat_default_values == {}
    assert console_values["paste_collapse_threshold"] == 120
    assert console_values["background_effects"]["scope"] == "transcript"
    assert workbench_scope_fallback is True


@pytest.mark.asyncio
@private_profile_test
def test_settings_on_key_treats_detached_screen_focus_as_absent(request):
    app = _build_test_app()
    screen = SettingsScreen(app)

    screen.on_key(Key("slash", "/"))

    assert screen.category_search_query == ""


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_background_workbench_loaded_scope_mounts_as_transcript(
    request,
):
    app = _build_test_app()
    app.app_config["console"] = {
        "background_effects": {
            "enabled": True,
            "effect": "rain",
            "scope": "workbench",
            "intensity": "low",
            "fps": 6,
        },
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        scope = screen.query_one("#settings-console-background-effect-scope", Select)

        assert scope.value == "transcript"
        await _wait_for_settings_text(
            screen,
            pilot,
            "Workbench scope is not available in this build; using Transcript scope.",
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_saves_global_defaults(request, monkeypatch):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "streaming": True,
        "temperature": 0.7,
        "top_p": 0.95,
    }
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        # TASK-33007.7, rewritten on purpose: an On/Off Select, not a Checkbox.
        streaming = screen.query_one("#settings-console-default-streaming", Select)
        temperature = screen.query_one("#settings-console-default-temperature", Input)
        top_p = screen.query_one("#settings-console-default-top-p", Input)
        min_p = screen.query_one("#settings-console-default-min-p", Input)
        top_k = screen.query_one("#settings-console-default-top-k", Input)
        max_tokens = screen.query_one("#settings-console-default-max-tokens", Input)
        seed = screen.query_one("#settings-console-default-seed", Input)
        presence_penalty = screen.query_one(
            "#settings-console-default-presence-penalty", Input
        )
        frequency_penalty = screen.query_one(
            "#settings-console-default-frequency-penalty", Input
        )
        reasoning_effort = screen.query_one(
            "#settings-console-default-reasoning-effort", Select
        )
        reasoning_summary = screen.query_one(
            "#settings-console-default-reasoning-summary", Select
        )
        verbosity = screen.query_one("#settings-console-default-verbosity", Select)
        thinking_effort = screen.query_one(
            "#settings-console-default-thinking-effort", Select
        )
        thinking_budget = screen.query_one(
            "#settings-console-default-thinking-budget-tokens", Input
        )

        streaming.value = "false"
        screen.handle_console_default_streaming_changed(
            Select.Changed(streaming, "false")
        )
        temperature.value = "0.33"
        screen.handle_console_default_temperature_changed(
            Input.Changed(temperature, temperature.value)
        )
        top_p.value = "0.81"
        screen.handle_console_default_top_p_changed(Input.Changed(top_p, top_p.value))
        min_p.value = "0.04"
        screen.handle_console_default_min_p_changed(Input.Changed(min_p, min_p.value))
        top_k.value = "42"
        screen.handle_console_default_top_k_changed(Input.Changed(top_k, top_k.value))
        max_tokens.value = "2048"
        screen.handle_console_default_max_tokens_changed(
            Input.Changed(max_tokens, max_tokens.value)
        )
        seed.value = "123"
        screen.handle_console_default_seed_changed(Input.Changed(seed, seed.value))
        presence_penalty.value = "0.2"
        screen.handle_console_default_presence_penalty_changed(
            Input.Changed(presence_penalty, presence_penalty.value)
        )
        frequency_penalty.value = "0.3"
        screen.handle_console_default_frequency_penalty_changed(
            Input.Changed(frequency_penalty, frequency_penalty.value)
        )
        reasoning_effort.value = "high"
        screen.handle_console_default_reasoning_effort_changed(
            Select.Changed(reasoning_effort, reasoning_effort.value)
        )
        reasoning_summary.value = "auto"
        screen.handle_console_default_reasoning_summary_changed(
            Select.Changed(reasoning_summary, reasoning_summary.value)
        )
        verbosity.value = "medium"
        screen.handle_console_default_verbosity_changed(
            Select.Changed(verbosity, verbosity.value)
        )
        thinking_effort.value = "low"
        screen.handle_console_default_thinking_effort_changed(
            Select.Changed(thinking_effort, thinking_effort.value)
        )
        thinking_budget.value = "4096"
        screen.handle_console_default_thinking_budget_tokens_changed(
            Input.Changed(thinking_budget, thinking_budget.value)
        )

        assert "Unsaved" in _visible_text(screen)

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Console behavior settings saved.")

    assert saved == [
        {
            "chat_defaults": {
                "streaming": False,
                "temperature": 0.33,
                "top_p": 0.81,
                "min_p": 0.04,
                "top_k": 42,
                "max_tokens": 2048,
                "seed": 123,
                "presence_penalty": 0.2,
                "frequency_penalty": 0.3,
                "reasoning_effort": "high",
                "reasoning_summary": "auto",
                "verbosity": "medium",
                "thinking_effort": "low",
                "thinking_budget_tokens": 4096,
            }
        }
    ]
    assert app.app_config["chat_defaults"] == {
        "streaming": False,
        "temperature": 0.33,
        "top_p": 0.81,
        "min_p": 0.04,
        "top_k": 42,
        "max_tokens": 2048,
        "seed": 123,
        "presence_penalty": 0.2,
        "frequency_penalty": 0.3,
        "reasoning_effort": "high",
        "reasoning_summary": "auto",
        "verbosity": "medium",
        "thinking_effort": "low",
        "thinking_budget_tokens": 4096,
    }


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_settings_console_behavior_saves_display_name_exactly(monkeypatch):
    # TASK-15512: real-app mount + guarded config loader under the per-test
    # sandbox trips the config-participant admission; keep the
    # collection-time profile (TASK-32873 per-node enrollment).
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"user_display_name": "Rowan"}
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        refresh_signals = []

        def broken_refresh(generation):
            refresh_signals.append(generation)
            raise RuntimeError("broken Console refresh hook")

        monkeypatch.setattr(
            screen,
            "request_console_identity_refresh",
            broken_refresh,
            raising=False,
        )
        field = screen.query_one("#settings-console-default-user-display-name", Input)
        field.value = "Captain Rowan"
        screen.handle_console_default_user_display_name_changed(
            Input.Changed(field, field.value)
        )

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Console behavior settings saved.")

    assert saved == [{"chat_defaults": {"user_display_name": "Captain Rowan"}}]
    assert app.app_config["chat_defaults"] == {"user_display_name": "Captain Rowan"}
    assert app._console_identity_refresh_generation == 1
    assert refresh_signals == [1]


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_rejects_overwide_cjk_display_name_atomically(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"user_display_name": "Rowan"}
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        field = screen.query_one("#settings-console-default-user-display-name", Input)
        field.value = "界" * 25
        screen.handle_console_default_user_display_name_changed(
            Input.Changed(field, field.value)
        )

        await pilot.click("#settings-save-category")

        assert "Display name must fit within 48 terminal cells." in _visible_text(
            screen
        )

    assert saved == []
    assert app.app_config["chat_defaults"] == {"user_display_name": "Rowan"}


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_display_name_revert_restores_loaded_value(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"user_display_name": "Rowan"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        field = screen.query_one("#settings-console-default-user-display-name", Input)
        field.value = "Captain Rowan"
        screen.handle_console_default_user_display_name_changed(
            Input.Changed(field, field.value)
        )

        await pilot.click("#settings-revert-category")
        await pilot.pause()
        await pilot.click("#confirm-button")
        await pilot.pause()

        assert (
            screen.query_one("#settings-console-default-user-display-name", Input).value
            == "Rowan"
        )
        assert screen.query_one("#settings-save-category", Button).disabled is True


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_uses_batched_save_adapter(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["console"] = {
        "collapse_large_pastes": True,
        "paste_collapse_threshold": 50,
    }
    app.app_config["chat_defaults"] = {
        "provider": "llama_cpp",
        "model": "gpt-4o",
        "streaming": True,
        "temperature": 0.7,
        "top_p": 0.95,
    }
    batched_calls = []

    class FakeAdapter:
        def save_sections(self, section_values):
            batched_calls.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    # TASK-1310 + Qodo #1081: 1df0c4cb4 removed settings_screen's import of
    # the per-key save_setting_to_cli_config helper, but a future change
    # could re-import it and quietly reintroduce per-key writes ALONGSIDE the
    # batched save -- the positive assertion below would still pass. Plant a
    # tripwire on the (absent) legacy name so any reintroduced call fails
    # loudly instead.
    legacy_calls = []
    monkeypatch.setattr(
        settings_screen_module,
        "save_setting_to_cli_config",
        lambda *a, **k: legacy_calls.append((a, k)),
        raising=False,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        threshold = screen.query_one(
            "#settings-console-paste-collapse-threshold", Input
        )
        # TASK-33007.7, rewritten on purpose: an On/Off Select, not a Checkbox.
        streaming = screen.query_one("#settings-console-default-streaming", Select)

        threshold.value = "120"
        screen.handle_console_paste_threshold_changed(
            Input.Changed(threshold, threshold.value)
        )
        streaming.value = "false"
        screen.handle_console_default_streaming_changed(
            Select.Changed(streaming, "false")
        )

        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Console behavior settings saved.")

    assert batched_calls == [
        {
            "console": {"paste_collapse_threshold": 120},
            "chat_defaults": {"streaming": False},
        }
    ]
    assert app.app_config["console"]["paste_collapse_threshold"] == 120
    assert app.app_config["chat_defaults"]["provider"] == "llama_cpp"
    assert app.app_config["chat_defaults"]["model"] == "gpt-4o"
    assert app.app_config["chat_defaults"]["streaming"] is False
    assert legacy_calls == [], (
        "Console Behavior must save atomically through the batched adapter; "
        "a legacy per-key save_setting_to_cli_config call was reintroduced"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field_id", "handler_name", "value", "message"),
    (
        (
            "#settings-console-default-temperature",
            "handle_console_default_temperature_changed",
            "2.1",
            "Temperature must be between 0.0 and 2.0.",
        ),
        (
            "#settings-console-default-top-p",
            "handle_console_default_top_p_changed",
            "1.1",
            "Top P must be between 0.0 and 1.0.",
        ),
        (
            "#settings-console-default-max-tokens",
            "handle_console_default_max_tokens_changed",
            "0",
            "Max tokens must be a whole number of at least 1.",
        ),
        (
            "#settings-console-default-min-p",
            "handle_console_default_min_p_changed",
            "1.1",
            "Min P must be between 0.0 and 1.0.",
        ),
        (
            "#settings-console-default-thinking-budget-tokens",
            "handle_console_default_thinking_budget_tokens_changed",
            "128",
            "Thinking budget must be a whole number of at least 1024.",
        ),
    ),
)
@private_profile_test
async def test_settings_console_behavior_rejects_invalid_global_defaults(
    request,
    monkeypatch,
    field_id,
    handler_name,
    value,
    message,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "streaming": True,
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 2048,
    }
    saved = []
    # TASK-1310: 1df0c4cb4 removed settings_screen's import of the per-key
    # save_setting_to_cli_config helper; Console Behavior saves exclusively
    # through settings_config_adapter's batched save_settings_to_cli_config.
    monkeypatch.setattr(
        "tldw_chatbook.UI.Settings_Modules.settings_config_adapter.save_settings_to_cli_config",
        lambda section_values: saved.append(section_values) or True,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        field = screen.query_one(field_id, Input)
        field.value = value
        getattr(screen, handler_name)(Input.Changed(field, value))

        await pilot.click("#settings-save-category")

        assert message in _visible_text(screen)

    assert saved == []
    assert app.app_config["chat_defaults"] == {
        "streaming": True,
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 2048,
    }


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_revert_restores_global_defaults(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "streaming": True,
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 2048,
    }
    saved = []
    # TASK-1310: 1df0c4cb4 removed settings_screen's import of the per-key
    # save_setting_to_cli_config helper; Console Behavior saves exclusively
    # through settings_config_adapter's batched save_settings_to_cli_config.
    monkeypatch.setattr(
        "tldw_chatbook.UI.Settings_Modules.settings_config_adapter.save_settings_to_cli_config",
        lambda section_values: saved.append(section_values) or True,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.CONSOLE_BEHAVIOR,
            selector="#settings-console-default-temperature",
        )
        temperature = screen.query_one("#settings-console-default-temperature", Input)
        temperature.value = "0.33"
        screen.handle_console_default_temperature_changed(
            Input.Changed(temperature, temperature.value)
        )

        assert "Unsaved" in _visible_text(screen)

        await pilot.click("#settings-revert-category")
        await pilot.pause()
        # task-1340: revert of a dirty category asks for confirmation first.
        await pilot.click("#confirm-button")
        await pilot.pause()

        await _wait_for_settings_value(
            screen,
            pilot,
            "#settings-console-default-temperature",
            "0.7",
            Input,
        )
        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert "No unsaved changes" in _visible_text(screen)

    assert saved == []
    assert app.app_config["chat_defaults"] == {
        "streaming": True,
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 2048,
    }


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_revert_button_works_with_input_focus(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "streaming": True,
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 2048,
    }
    saved = []
    # TASK-1310: 1df0c4cb4 removed settings_screen's import of the per-key
    # save_setting_to_cli_config helper; Console Behavior saves exclusively
    # through settings_config_adapter's batched save_settings_to_cli_config.
    monkeypatch.setattr(
        "tldw_chatbook.UI.Settings_Modules.settings_config_adapter.save_settings_to_cli_config",
        lambda section_values: saved.append(section_values) or True,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        temperature = screen.query_one("#settings-console-default-temperature", Input)
        temperature.focus()
        temperature.value = "0.33"
        screen.handle_console_default_temperature_changed(
            Input.Changed(temperature, temperature.value)
        )

        screen.handle_revert_category(
            Button.Pressed(screen.query_one("#settings-revert-category", Button))
        )
        await pilot.pause()
        # task-1340: revert of a dirty category asks for confirmation first.
        await pilot.click("#confirm-button")
        await pilot.pause()

        assert (
            screen.query_one("#settings-console-default-temperature", Input).value
            == "0.7"
        )
        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert "No unsaved changes" in _visible_text(screen)

    assert saved == []
    assert app.app_config["chat_defaults"]["temperature"] == 0.7


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_behavior_revert_discards_draft(request, monkeypatch):
    app = _build_test_app()
    app.app_config["console"] = {"collapse_large_pastes": True}
    saved = []

    # TASK-1310: 1df0c4cb4 removed settings_screen's import of the per-key
    # save_setting_to_cli_config helper; Console Behavior saves exclusively
    # through settings_config_adapter's batched save_settings_to_cli_config.
    monkeypatch.setattr(
        "tldw_chatbook.UI.Settings_Modules.settings_config_adapter.save_settings_to_cli_config",
        lambda section_values: saved.append(section_values) or True,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        await _click_scrolled_settings_checkbox(
            screen, pilot, "#settings-console-collapse-large-pastes-toggle"
        )

        assert "Unsaved" in _visible_text(screen)

        await pilot.click("#settings-revert-category")
        await pilot.pause()
        # task-1340: revert of a dirty category asks for confirmation first.
        await pilot.click("#confirm-button")
        await pilot.pause()
        assert "No unsaved changes" in _visible_text(screen)

    assert saved == []
    assert app.app_config["console"]["collapse_large_pastes"] is True


@pytest.mark.asyncio
@private_profile_test
async def test_settings_read_only_overview_hides_actions_and_clean_privacy_disables_them(
    request,
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)

        await _wait_for_settings_text(
            screen,
            pilot,
            "Guided edits: choose Providers or Console.",
        )
        # task-1585: non-editable categories no longer render the pair at
        # all (a permanently-disabled pair was dim-on-dim noise); the
        # guided-edits state row still explains where to act.
        assert not screen.query("#settings-save-category")
        assert not screen.query("#settings-revert-category")
        assert "Guided edits: choose Providers or Console." in _visible_text(screen)

        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.PRIVACY_SECURITY,
            expected_text=(
                "Key encryption, Canvas availability and create auto-open are editable; hard quotas, privacy posture, and secret values remain read-only and redacted."
            ),
        )
        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert screen.query_one("#settings-revert-category", Button).disabled is True
        visible = _visible_text(screen)
        assert (
            "Key encryption, Canvas availability and create auto-open are editable; hard quotas, privacy posture, and secret values remain read-only and redacted."
            in visible
        )
        assert "Check Privacy" in visible


@pytest.mark.asyncio
@private_profile_test
async def test_settings_console_guided_save_revert_enable_only_when_dirty(request):
    app = _build_test_app()
    app.app_config["console"] = {"collapse_large_pastes": True}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)

        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert screen.query_one("#settings-revert-category", Button).disabled is True
        assert "Guided edits: change a field first." in _visible_text(screen)

        await _click_scrolled_settings_checkbox(
            screen, pilot, "#settings-console-collapse-large-pastes-toggle"
        )

        assert screen.query_one("#settings-save-category", Button).disabled is False
        assert screen.query_one("#settings-revert-category", Button).disabled is False
        assert "Guided edits: Save or Revert changes." in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_uses_effective_console_source(request):
    app = _build_test_app()
    app.chat_api_provider_value = "OpenAI"
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "llama_cpp" in text
        assert "qwen" in text
        # TASK-33007.2, rewritten on purpose: the readiness block's "Provider
        # source" / "Model source" lines are the rows' Source words now.
        for selector in ("#settings-provider-source", "#settings-model-source"):
            assert (
                str(screen.query_one(selector, Static).renderable) == "new-chat default"
            ), selector
        assert screen.query_one("#settings-provider-value", Select).value == "llama_cpp"
        assert screen.query_one("#settings-model-value", Input).value == "qwen"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_renders_catalog_select_with_visible_value(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        provider = screen.query_one("#settings-provider-value", Select)

        assert provider.value == "llama_cpp"
        assert provider.has_class("-textual-compact")
        assert "Provider catalog" in _visible_text(screen)
        assert "llama.cpp" in _visible_text(screen)


# task-15510 was pinned here as a strict xfail, and task-15475 flipped it to
# XPASS. Spy-probed rather than reasoned about, because the obvious story is
# wrong: `_apply_navigation_provider_context` still runs and its
# unsaved-changes guard still returns early (measured `guard_dirty=True` on
# this tree, as on dev) -- it writes nothing either way.
#
# What actually lands the model is the DETAIL PANE's own compose:
# `_provider_display_setting_values()` returns the navigation provider/model
# whenever no provider draft exists yet, and task-15475 leaves the pane
# composed exactly once in that state (measured: a single call, `draft=False`,
# returning huggingface / meta-llama/test-model). The screen-level recomposes
# this task removed were what re-composed the pane later, after a draft
# existed, snapping the field back to the previous provider's model.
#
# So the user-visible defect is fixed here, but the ordering task-15510
# describes -- the guard firing against a draft the navigation itself created
# -- is untouched and remains that task's to close. Its sibling xfail
# (`..._does_not_create_provider_draft`) still xfails for the same reason.
# The strict marker did its job by flipping loudly; the test is a live pin now.


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_navigation_context_uses_one_presentation_identity(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen"}
    app.app_config["api_settings"] = {
        "llama_cpp": {"api_url": "http://127.0.0.1:9099/v1"},
        "huggingface": {
            "api_url": "https://huggingface.example/v1",
            "api_key_env_var": "HUGGINGFACE_API_KEY",
        },
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        screen.apply_navigation_context(
            {
                "category": SettingsCategoryId.PROVIDERS_MODELS.value,
                "provider": "huggingface",
                "model": "meta-llama/test-model",
            }
        )
        await pilot.pause()
        await pilot.pause()

        picker = screen.query_one("#settings-provider-picker", OptionList)
        highlighted = picker.get_option_at_index(picker.highlighted)
        assert getattr(highlighted, "provider_id", None) == "huggingface"
        assert (
            screen.query_one("#settings-provider-value", Select).value == "huggingface"
        )
        assert screen.query_one("#settings-model-value", Input).value == (
            "meta-llama/test-model"
        )
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        credential = screen.query_one("#settings-provider-credential-env-var", Input)
        assert endpoint.value == "https://huggingface.example/v1"
        assert credential.value == "HUGGINGFACE_API_KEY"
        assert screen._provider_loaded_setting_values()["provider"] == "llama_cpp"
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.PROVIDERS_MODELS
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", ["category_departure", "recompose"])
@private_profile_test
async def test_settings_provider_route_echoes_do_not_survive_widget_lifecycle(
    request,
    lifecycle,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen"}
    app.app_config["api_settings"] = {
        "llama_cpp": {
            "api_url": "http://127.0.0.1:8080/v1",
            "api_key_env_var": "LLAMA_CPP_API_KEY",
        },
        "huggingface": {
            "api_url": "https://huggingface.example/v1/route-target",
            "api_key_env_var": "HUGGINGFACE_ROUTE_TARGET_API_KEY",
        },
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        target_endpoint = "https://huggingface.example/v1/route-target"
        target_env = "HUGGINGFACE_ROUTE_TARGET_API_KEY"
        screen._navigation_provider = "huggingface"
        screen._navigation_model = "meta-llama/route-target"

        screen._apply_navigation_provider_context(
            "huggingface",
            "meta-llama/route-target",
        )

        assert screen._provider_endpoint_suppress_queue == [target_endpoint]
        assert screen._provider_credential_env_var_suppress_queue == [target_env]
        screen._clear_navigation_provider_context()
        if lifecycle == "category_departure":
            screen._select_category(SettingsCategoryId.OVERVIEW.value)
            await pilot.pause()
            screen._select_category(SettingsCategoryId.PROVIDERS_MODELS.value)
            await pilot.pause()
        else:
            await screen.recompose()
            await pilot.pause()

        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        credential_env = screen.query_one(
            "#settings-provider-credential-env-var", Input
        )
        endpoint.value = target_endpoint
        credential_env.value = target_env
        await pilot.pause()

        draft = screen._provider_draft()
        assert draft is not None
        assert draft.values["endpoint"] == target_endpoint
        assert draft.values["credential_env_var"] == target_env
        assert endpoint.value == target_endpoint
        assert credential_env.value == target_env
        assert screen.query_one("#settings-save-category", Button).disabled is False
        assert screen._provider_endpoint_suppress_queue == []
        assert screen._provider_credential_env_var_suppress_queue == []


@pytest.mark.asyncio
@private_profile_test
async def test_settings_navigation_context_can_preselect_provider_category_target(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)

        screen.apply_navigation_context(
            {
                "category": SettingsCategoryId.PROVIDERS_MODELS.value,
                "provider": "huggingface",
                "model": "meta-llama/test-model",
            }
        )
        await _wait_for_settings_value(
            screen,
            pilot,
            "#settings-provider-value",
            "huggingface",
            Select,
        )
        await _wait_for_settings_value(
            screen,
            pilot,
            "#settings-model-value",
            "meta-llama/test-model",
            Input,
        )

        assert screen.active_category == SettingsCategoryId.PROVIDERS_MODELS.value
        assert (
            screen.query_one("#settings-provider-value", Select).value == "huggingface"
        )
        assert (
            screen.query_one("#settings-model-value", Input).value
            == "meta-llama/test-model"
        )
        assert "HUGGINGFACE_API_KEY" in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_navigation_context_focuses_api_key_field(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {"openai": {"api_key_env_var": "OPENAI_API_KEY"}}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        # Settle the mount-time sync-rows worker FIRST so its landing cannot
        # race the navigation focus dance nondeterministically -- the
        # interleaved case has its own deterministic test below (task-290).
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        screen.apply_navigation_context(
            {
                "category": SettingsCategoryId.PROVIDERS_MODELS.value,
                "provider": "openai",
                "model": "gpt-4.1",
                "field": "api_key",
            }
        )
        await pilot.pause()
        await pilot.pause()

        api_key = screen.query_one("#settings-provider-api-key", Input)
        assert api_key.has_focus


def _stage_conversation_settings_return_intent(app, *, provider: str = "openai"):
    app.pending_handoffs = PendingHandoffStore()
    intent = ConversationSettingsReturnIntent(
        session_id="console-session-return",
        settings_revision=3,
        active_view="model",
        focus_control_id="console-settings-model-change",
    )
    revision = app.pending_handoffs.stage(
        HandoffChannel.CONVERSATION_SETTINGS_RETURN,
        intent,
    )
    target = ProviderSettingsNavigationTarget(
        category="providers-models",
        provider=provider,
        model="gpt-5" if provider == "openai" else "claude-3-5-sonnet",
        field="api_key",
        return_revision=revision,
    )
    return intent, target


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_clean_deep_link_focuses_exact_provider_credential(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {
        "openai": {},
        "anthropic": {},
    }
    _intent, target = _stage_conversation_settings_return_intent(
        app, provider="anthropic"
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        screen.apply_navigation_context(target.to_context())
        await _wait_for_selector(screen, pilot, "#settings-provider-api-key")
        for _ in range(20):
            if screen.query_one("#settings-provider-api-key", Input).has_focus:
                break
            await pilot.pause(0.05)

        assert screen.active_category == SettingsCategoryId.PROVIDERS_MODELS.value
        assert screen.query_one("#settings-provider-value", Select).value == "anthropic"
        assert (
            screen.query_one("#settings-model-value", Input).value
            == "claude-3-5-sonnet"
        )
        assert screen.query_one("#settings-provider-api-key", Input).has_focus


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_preserves_explicit_unselected_model(
    request,
):
    """A first-run ``model=None`` target must not inherit a configured default."""

    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    app.pending_handoffs = PendingHandoffStore()
    intent = ConversationSettingsReturnIntent(
        session_id="console-session-first-run",
        settings_revision=0,
        active_view="model",
        focus_control_id="console-settings-model-change",
    )
    revision = app.pending_handoffs.stage(
        HandoffChannel.CONVERSATION_SETTINGS_RETURN,
        intent,
    )
    target = ProviderSettingsNavigationTarget(
        category="providers-models",
        provider="openai",
        model=None,
        field="api_key",
        return_revision=revision,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(100, 30)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        screen.apply_navigation_context(target.to_context())
        await _wait_for_settings_value(
            screen,
            pilot,
            "#settings-model-value",
            "",
            Input,
        )

        assert screen.query_one("#settings-provider-value", Select).value == "openai"
        assert screen.query_one("#settings-model-value", Input).value == ""
        assert screen.query_one("#settings-provider-api-key", Input).has_focus


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_preserves_same_provider_draft_and_discloses_fields(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {"api_key_env_var": "OPENAI_API_KEY"}}
    _intent, target = _stage_conversation_settings_return_intent(app)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        draft = SettingsDraft(category=SettingsCategoryId.PROVIDERS_MODELS)
        draft.set_value("endpoint", "", "https://draft.example/v1")
        draft.set_value("api_key", "", "DUMMY-DRAFT-SECRET")
        screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] = draft

        screen.apply_navigation_context(target.to_context())
        await pilot.pause()
        await pilot.pause()

        assert screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] is draft
        assert screen.query_one("#settings-provider-api-key", Input).has_focus
        summary = screen.query_one(
            "#settings-provider-existing-changes-summary", Static
        )
        summary_text = str(summary.renderable)
        assert summary.display is True
        assert "API key" in summary_text
        assert "Endpoint" in summary_text
        assert "DUMMY-DRAFT-SECRET" not in summary_text
        assert "draft.example" not in summary_text


@pytest.mark.asyncio
@private_profile_test
async def test_provider_navigation_conflict_requires_review_discard_or_return(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {
        "openai": {"api_key_env_var": "OPENAI_API_KEY"},
        "anthropic": {"api_key_env_var": "ANTHROPIC_API_KEY"},
    }
    intent, target = _stage_conversation_settings_return_intent(
        app, provider="anthropic"
    )
    host = ConversationReturnSettingsHarness(app)

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        draft = SettingsDraft(category=SettingsCategoryId.PROVIDERS_MODELS)
        draft.set_value("endpoint", "", "https://draft.example/v1")
        screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] = draft

        screen.apply_navigation_context(target.to_context())
        # TASK-39046: the navigation's pane swap rebuilds these panes and ends
        # by focusing the rail button. Read them, and press Review, only after
        # the swap's queued follow-ups ran, so Review's focus queues behind
        # the swap's instead of losing to it.
        swap_landed = asyncio.Event()
        screen._after_category_panes(swap_landed.set)
        await asyncio.wait_for(swap_landed.wait(), timeout=10)
        await pilot.pause()

        assert screen.query_one("#settings-provider-value", Select).value == "openai"
        assert screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] is draft
        conflict = screen.query_one("#settings-provider-navigation-conflict")
        assert conflict.display is True
        assert "Endpoint" in _visible_text(conflict)
        assert screen.query_one("#settings-provider-conflict-review", Button).label == (
            "Review existing changes"
        )
        assert (
            str(screen.query_one("#settings-provider-conflict-discard", Button).label)
            == "Discard changes and configure Anthropic"
        )
        assert screen.query_one("#settings-provider-conflict-return", Button).label == (
            "Return to Chat settings"
        )

        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        screen.query_one("#settings-provider-conflict-review", Button).press()
        # Review's focus is deferred (press, handler, then the app's queue);
        # with no swap left to take it, wait for it to land.
        for _ in range(100):
            if endpoint.has_focus:
                break
            await pilot.pause(0.05)
        assert endpoint.has_focus
        assert screen.query_one("#settings-provider-value", Select).value == "openai"

        screen.query_one("#settings-provider-conflict-return", Button).press()
        # The return posts its navigation through the screen to the app;
        # wait for its arrival, not for one pause (TASK-39046: 0 == 1 at load).
        for _ in range(200):
            if host.navigation_messages:
                break
            await pilot.pause(0.05)
        assert len(host.navigation_messages) == 1
        return_context = host.navigation_messages[0].screen_context
        assert set(return_context) == {
            "session_id",
            "settings_revision",
            "active_view",
            "focus_control_id",
            "return_revision",
            "outcome",
        }
        assert "draft.example" not in repr(return_context)
        returned = ConsoleSettingsReturnTarget.from_context(return_context)
        assert returned is not None
        assert returned.outcome is ConversationSettingsReturnOutcome.WITHOUT_SAVING
        assert returned.return_revision == target.return_revision
        assert returned.session_id == intent.session_id
        assert screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] is draft


@pytest.mark.asyncio
@private_profile_test
async def test_provider_navigation_conflict_discard_explicitly_applies_staged_target(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {
        "openai": {},
        "anthropic": {"api_key_env_var": "ANTHROPIC_API_KEY"},
    }
    _intent, target = _stage_conversation_settings_return_intent(
        app, provider="anthropic"
    )
    host = ConversationReturnSettingsHarness(app)

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        draft = SettingsDraft(category=SettingsCategoryId.PROVIDERS_MODELS)
        draft.set_value("endpoint", "", "https://draft.example/v1")
        screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] = draft
        screen.apply_navigation_context(target.to_context())
        await pilot.pause()

        screen.query_one("#settings-provider-conflict-discard", Button).press()
        await pilot.pause()
        await pilot.pause()

        assert SettingsCategoryId.PROVIDERS_MODELS not in screen._settings_drafts
        assert screen.query_one("#settings-provider-value", Select).value == "anthropic"
        assert screen.query_one("#settings-provider-api-key", Input).has_focus
        assert (
            screen.query_one("#settings-provider-navigation-conflict").display is False
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "changed_selector",
        "changed_value",
        "expected_outcome",
        "expected_continuation_copy",
    ),
    (
        (
            "#settings-provider-api-key",
            "DUMMY-OPENAI-RETURN-KEY",
            ConversationSettingsReturnOutcome.CREDENTIAL_SAVED,
            "Credential saved. Return to Chat settings to check readiness; "
            "provider acceptance is not yet verified.",
        ),
        (
            "#settings-provider-endpoint-value",
            "https://api.openai.example/v1",
            ConversationSettingsReturnOutcome.PROVIDER_SETTINGS_SAVED,
            "Provider settings saved. Return to Chat settings to check "
            "readiness; generation is not yet verified.",
        ),
    ),
)
@private_profile_test
async def test_conversation_settings_return_save_shows_typed_continuation(
    request,
    monkeypatch,
    changed_selector,
    changed_value,
    expected_outcome,
    expected_continuation_copy,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    intent, target = _stage_conversation_settings_return_intent(app)
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = ConversationReturnSettingsHarness(app)

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen.apply_navigation_context(target.to_context())
        await pilot.pause()
        await pilot.pause()
        screen.query_one(changed_selector, Input).value = changed_value
        await pilot.pause()

        screen.action_settings_save_category(allow_text_entry_focus=True)
        await pilot.pause()

        assert mutations
        continuation = screen.query_one("#settings-provider-return-continuation")
        assert continuation.display is True
        assert expected_continuation_copy in _visible_text(screen)
        assert screen.query_one("#settings-provider-return", Button).label == (
            "Return to Chat settings"
        )
        assert screen.query_one("#settings-provider-stay", Button).label == (
            "Stay in Settings"
        )

        screen.query_one("#settings-provider-return", Button).press()
        await pilot.pause()

        return_context = host.navigation_messages[0].screen_context
        assert set(return_context) == {
            "session_id",
            "settings_revision",
            "active_view",
            "focus_control_id",
            "return_revision",
            "outcome",
        }
        assert changed_value not in repr(return_context)
        returned = ConsoleSettingsReturnTarget.from_context(return_context)
        assert returned is not None
        assert returned.outcome is expected_outcome
        assert returned.session_id == intent.session_id


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_keeps_mounted_credential_out_of_transfer_surfaces(
    request,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
):
    """The Settings-owned masked key never enters return UI or coordination data."""
    credential = "TASK30010-mounted-api-key-sentinel-7ce14b"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    snapshot_marker = "TASK30010-linked-private-console-snapshot-31d5"
    suspended_snapshot = ConsoleSettingsDraftSnapshot(
        settings=ConsoleSessionSettings(
            provider="openai",
            model="gpt-5",
            system_prompt=snapshot_marker,
        ),
        context_policy_overrides=ConsoleContextPolicyOverrides(),
        raw_values={"console-settings-base-url": ""},
        provider_model_drafts={"openai": "gpt-5"},
        provider_base_url_drafts={},
        active_view="model",
        scroll_anchor=2,
        focus_control_id="console-settings-model-change",
        disclosure_state={
            "advanced_generation": False,
            "connection_details": False,
        },
    )
    console_store = ConsoleChatStore()
    console_store.create_session(
        settings=ConsoleSessionSettings(
            provider="openai",
            model="gpt-5",
            system_prompt="Committed mounted-journey prompt",
        )
    )
    console_screen = _bare_console_state_screen(console_store)
    console_screen._suspended_conversation_settings = suspended_snapshot
    console_screen._suspended_conversation_settings_token = 1
    seeded_console_snapshot = console_screen._serialize_native_console_state()
    if seeded_console_snapshot is None:
        pytest.fail("Console serializer produced no snapshot", pytrace=False)
    runtime_identity = app._current_runtime_identity()
    app.screen_state_store.save(
        TAB_CHAT,
        seeded_console_snapshot,
        runtime_identity,
    )
    intent, target = _stage_conversation_settings_return_intent(app)
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = ConversationReturnSettingsHarness(app)

    from loguru import logger as loguru_logger

    caplog.set_level(logging.DEBUG)
    python_marker = "TASK30010-settings-python-capture-live"
    loguru_marker = "TASK30010-settings-loguru-capture-live"
    private_values = (credential,)
    loguru_messages: list[str] = []
    python_capture = (False, False)
    loguru_capture = (False, False)
    sink_id = loguru_logger.add(loguru_messages.append, level="DEBUG")
    try:
        async with host.run_test(size=(180, 50)) as pilot:
            await _settle_settings_mount_storm(pilot)
            screen = _active_destination_screen(host)
            incoming_context = target.to_context()
            screen.apply_navigation_context(incoming_context)
            await _wait_for_selector(screen, pilot, "#settings-provider-api-key")

            api_key = screen.query_one("#settings-provider-api-key", Input)
            assert api_key.password is True
            api_key.value = credential
            screen.handle_provider_api_key_changed(Input.Changed(api_key, credential))
            await pilot.pause()

            _assert_private_values_absent(
                str(api_key.render()),
                private_values,
                surface_label="masked API-key field render",
            )
            frame = host.export_screenshot()
            _assert_public_text_present(
                frame,
                "Providers",
                surface_label="mounted Settings compositor frame",
            )
            _assert_private_values_absent(
                frame,
                private_values,
                surface_label="mounted Settings compositor frame",
            )

            claim = app.pending_handoffs.claim(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN
            )
            assert claim is not None
            _assert_private_values_absent(
                claim,
                private_values,
                surface_label="return handoff claim",
            )
            _assert_private_values_absent(
                claim.value,
                private_values,
                surface_label="return handoff value",
            )
            _assert_private_values_absent(
                claim.value.to_context(),
                private_values,
                surface_label="return handoff context",
            )
            assert app.pending_handoffs.release(claim) is True

            screen.action_settings_save_category(allow_text_entry_focus=True)
            await pilot.pause()
            assert mutations
            _assert_private_value_matches_opaquely(
                mutations[-1][0]["api_settings.openai"]["api_key"],
                credential,
                surface_label="isolated Settings credential persistence",
            )

            continuation = screen.save_state()["provider_return_continuation"]
            _assert_private_values_absent(
                continuation,
                private_values,
                surface_label="Settings continuation state",
            )
            _assert_private_values_absent(
                incoming_context,
                private_values,
                surface_label="incoming Settings navigation context",
            )

            screen.query_one("#settings-provider-return", Button).press()
            await pilot.pause()
            return_context = host.navigation_messages[0].screen_context
            _assert_private_values_absent(
                return_context,
                private_values,
                surface_label="outgoing Console return context",
            )
            returned = ConsoleSettingsReturnTarget.from_context(return_context)
            assert returned is not None
            assert returned.session_id == intent.session_id
            logging.getLogger(__name__).debug(python_marker)
            loguru_logger.debug(loguru_marker)
    finally:
        loguru_logger.remove(sink_id)
        python_log_text = caplog.text
        loguru_log_text = "".join(loguru_messages)
        python_capture = (
            python_marker in python_log_text,
            credential in python_log_text,
        )
        loguru_capture = (
            loguru_marker in loguru_log_text,
            credential in loguru_log_text,
        )
        caplog.clear()
        loguru_messages.clear()

    _assert_log_capture_is_live_and_private_free(
        saw_safe_marker=python_capture[0],
        saw_private_value=python_capture[1],
        surface_label="stdlib logging capture",
    )
    _assert_log_capture_is_live_and_private_free(
        saw_safe_marker=loguru_capture[0],
        saw_private_value=loguru_capture[1],
        surface_label="loguru capture",
    )
    linked_console_snapshot = app.screen_state_store.restore(
        TAB_CHAT,
        runtime_identity,
    )
    if linked_console_snapshot is None:
        pytest.fail("linked Console snapshot was not restored", pytrace=False)
    _assert_private_values_absent(
        linked_console_snapshot,
        private_values,
        surface_label="linked Console screen-state snapshot",
    )
    _assert_schema_key_absent(
        linked_console_snapshot,
        "api_key",
        surface_label="linked Console screen-state snapshot",
    )
    restored_suspended_snapshot = ConsoleSettingsDraftSnapshot.from_mapping(
        linked_console_snapshot.get("suspended_conversation_settings")
    )
    if restored_suspended_snapshot is None:
        pytest.fail("linked Console suspended draft was not restored", pytrace=False)
    _assert_private_value_matches_opaquely(
        restored_suspended_snapshot.settings.system_prompt,
        snapshot_marker,
        surface_label="linked Console suspended-draft identity",
    )

    injected_snapshot = deepcopy(linked_console_snapshot)
    injected_snapshot["suspended_conversation_settings"]["raw_values"][
        "console-settings-temperature"
    ] = credential
    with pytest.raises(pytest.fail.Exception) as injected_failure:
        _assert_private_values_absent(
            injected_snapshot,
            private_values,
            surface_label="linked Console screen-state snapshot",
        )
    injected_failure_text = str(injected_failure.value)
    _assert_private_values_absent(
        injected_failure_text,
        private_values,
        surface_label="linked snapshot failure artifact",
    )
    _assert_public_value_equal(
        injected_failure_text,
        "private value leaked through linked Console screen-state snapshot",
        surface_label="linked snapshot failure copy",
    )


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_is_single_flight_and_retries_after_failed_navigation(
    request,
    monkeypatch,
):
    """Queued duplicate Return events cannot release and repost the handoff."""

    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    _intent, target = _stage_conversation_settings_return_intent(app)
    _capture_provider_settings_mutations(monkeypatch)
    host = ConversationReturnSettingsHarness(app)

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen.apply_navigation_context(target.to_context())
        await pilot.pause()
        screen.query_one(
            "#settings-provider-api-key", Input
        ).value = "DUMMY-SINGLE-FLIGHT-KEY"
        await pilot.pause()
        screen.action_settings_save_category(allow_text_entry_focus=True)
        await pilot.pause()

        return_button = screen.query_one("#settings-provider-return", Button)
        return_button.press()
        for _ in range(20):
            if host.navigation_messages:
                break
            await pilot.pause(0.01)
        screen.handle_provider_return(Button.Pressed(return_button))
        await pilot.pause()

        assert len(host.navigation_messages) == 1
        assert screen._provider_return_navigation_in_progress is True
        assert return_button.disabled is True

        host.navigation_messages[0].report_completion(False)

        assert screen._provider_return_navigation_in_progress is False
        assert return_button.disabled is False
        assert (
            screen.query_one("#settings-provider-return-continuation").display is True
        )

        return_button.press()
        for _ in range(20):
            if len(host.navigation_messages) == 2:
                break
            await pilot.pause(0.01)

        assert len(host.navigation_messages) == 2


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_continuation_survives_fresh_settings_screen(
    request,
    monkeypatch,
):
    """Ordinary Settings replacement retains only the typed safe continuation."""

    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    _intent, target = _stage_conversation_settings_return_intent(app)
    _capture_provider_settings_mutations(monkeypatch)
    saved_state = None

    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(100, 30)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen.apply_navigation_context(target.to_context())
        await pilot.pause()
        screen.query_one(
            "#settings-provider-api-key", Input
        ).value = "DUMMY-STATE-ONLY-SECRET"
        await pilot.pause()
        screen.action_settings_save_category(allow_text_entry_focus=True)
        await pilot.pause()

        saved_state = screen.save_state()
        continuation = saved_state["provider_return_continuation"]
        assert set(continuation) == {"target", "conflict", "outcome"}
        assert continuation["target"] == target.to_context()
        assert continuation["conflict"] is False
        assert continuation["outcome"] == "credential_saved"
        assert "DUMMY-STATE-ONLY-SECRET" not in repr(continuation)

    assert saved_state is not None
    restored_host = DestinationHarness(
        app,
        "settings",
        restored_state=saved_state,
    )
    async with restored_host.run_test(size=(100, 30)) as pilot:
        await _settle_settings_mount_storm(pilot)
        restored = _active_destination_screen(restored_host)
        continuation = restored.query_one("#settings-provider-return-continuation")
        return_button = restored.query_one("#settings-provider-return", Button)

        assert continuation.display is True
        assert return_button.label == "Return to Chat settings"
        assert restored.query_one("#settings-provider-stay", Button).label == (
            "Stay in Settings"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_save_focuses_primary_return_above_compact_fold(
    request,
    monkeypatch,
):
    """Successful save makes the exact return action immediately actionable."""

    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    _intent, target = _stage_conversation_settings_return_intent(app)
    _capture_provider_settings_mutations(monkeypatch)
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(80, 24)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen.apply_navigation_context(target.to_context())
        await pilot.pause()
        screen.query_one(
            "#settings-provider-api-key", Input
        ).value = "DUMMY-COMPACT-RETURN-KEY"
        await pilot.pause()

        screen.action_settings_save_category(allow_text_entry_focus=True)
        for _ in range(40):
            return_button = screen.query_one("#settings-provider-return", Button)
            if return_button.has_focus:
                break
            await pilot.pause(0.05)

        return_button = screen.query_one("#settings-provider-return", Button)
        status = screen.query_one(
            "#settings-provider-return-continuation-status", Static
        )
        assert return_button.variant == "primary"
        assert return_button.has_focus
        assert return_button in host.screen._compositor.visible_widgets
        assert return_button.region.width > 0
        assert return_button.region.height > 0
        assert str(screen.query_one("#settings-provider-stay", Button).label) == (
            "Stay in Settings"
        )
        assert "check readiness" in str(status.renderable).lower()


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_save_failure_retains_draft_and_handoff(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    _intent, target = _stage_conversation_settings_return_intent(app)
    monkeypatch.setattr(
        settings_screen_module,
        "persist_provider_settings_atomic",
        lambda *_args, **_kwargs: ConfigMutationResult(False, False, "before_replace"),
    )
    host = ConversationReturnSettingsHarness(app)

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen.apply_navigation_context(target.to_context())
        await pilot.pause()
        screen.query_one(
            "#settings-provider-api-key", Input
        ).value = "DUMMY-OPENAI-FAILED-RETURN-KEY"
        await pilot.pause()

        screen.action_settings_save_category(allow_text_entry_focus=True)
        await pilot.pause()

        assert (
            screen.query_one("#settings-provider-return-continuation").display is False
        )
        assert SettingsCategoryId.PROVIDERS_MODELS in screen._settings_drafts
        claim = app.pending_handoffs.claim(HandoffChannel.CONVERSATION_SETTINGS_RETURN)
        assert claim is not None
        assert claim.revision == target.return_revision
        app.pending_handoffs.release(claim)


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_without_saving_is_single_flight_on_confirm(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    _intent, target = _stage_conversation_settings_return_intent(app)
    host = ConversationReturnSettingsHarness(app)

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen.apply_navigation_context(target.to_context())
        await pilot.pause()
        screen.query_one(
            "#settings-provider-api-key", Input
        ).value = "DUMMY-UNSAVED-RETURN-KEY"
        await pilot.pause()
        return_without_save = screen.query_one(
            "#settings-provider-return-without-save", Button
        )
        return_without_save.press()
        await pilot.pause()
        assert isinstance(host.screen_stack[-1], ConfirmationDialog)
        assert host.navigation_messages == []
        screen.handle_provider_return_without_saving(
            Button.Pressed(return_without_save)
        )
        screen.handle_provider_return_without_saving(
            Button.Pressed(return_without_save)
        )
        await pilot.pause()
        assert (
            sum(
                isinstance(candidate, ConfirmationDialog)
                for candidate in host.screen_stack
            )
            == 1
        )
        assert screen._provider_return_confirmation_open is True
        assert screen._provider_return_navigation_in_progress is False
        assert all(
            screen.query_one(selector, Button).disabled
            for selector in (
                "#settings-provider-return",
                "#settings-provider-return-without-save",
                "#settings-provider-conflict-return",
            )
        )
        host.screen_stack[-1].query_one("#confirm-button", Button).press()
        await pilot.pause()
        await pilot.pause()

        assert len(host.navigation_messages) == 1
        assert screen._provider_return_confirmation_open is False
        assert screen._provider_return_navigation_in_progress is True
        returned = ConsoleSettingsReturnTarget.from_context(
            host.navigation_messages[0].screen_context
        )
        assert returned is not None
        assert returned.outcome is ConversationSettingsReturnOutcome.WITHOUT_SAVING
        assert SettingsCategoryId.PROVIDERS_MODELS not in screen._settings_drafts


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_without_saving_cancel_allows_retry(request):
    """Cancel clears the pre-dialog fence so one later return can proceed."""

    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    _intent, target = _stage_conversation_settings_return_intent(app)
    host = ConversationReturnSettingsHarness(app)

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen.apply_navigation_context(target.to_context())
        await pilot.pause()
        screen.query_one(
            "#settings-provider-api-key", Input
        ).value = "DUMMY-CANCELLED-RETURN-KEY"
        await pilot.pause()
        return_without_save = screen.query_one(
            "#settings-provider-return-without-save", Button
        )

        screen.handle_provider_return_without_saving(
            Button.Pressed(return_without_save)
        )
        await pilot.pause()
        assert isinstance(host.screen_stack[-1], ConfirmationDialog)
        assert screen._provider_return_confirmation_open is True
        assert screen._provider_return_navigation_in_progress is False
        host.screen_stack[-1].query_one("#cancel-button", Button).press()
        await pilot.pause()
        await pilot.pause()

        assert host.screen_stack[-1] is screen
        assert screen._provider_return_confirmation_open is False
        assert screen._provider_return_navigation_in_progress is False
        assert return_without_save.disabled is False
        assert host.navigation_messages == []

        screen.handle_provider_return_without_saving(
            Button.Pressed(return_without_save)
        )
        await pilot.pause()
        assert isinstance(host.screen_stack[-1], ConfirmationDialog)
        assert screen._provider_return_confirmation_open is True
        assert screen._provider_return_navigation_in_progress is False
        assert (
            sum(
                isinstance(candidate, ConfirmationDialog)
                for candidate in host.screen_stack
            )
            == 1
        )


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_settings_return_stay_settles_exact_handoff(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-5"}
    app.app_config["api_settings"] = {"openai": {}}
    _intent, target = _stage_conversation_settings_return_intent(app)
    _capture_provider_settings_mutations(monkeypatch)
    host = ConversationReturnSettingsHarness(app)

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen.apply_navigation_context(target.to_context())
        await pilot.pause()
        screen.query_one(
            "#settings-provider-api-key", Input
        ).value = "DUMMY-OPENAI-STAY-KEY"
        await pilot.pause()
        screen.action_settings_save_category(allow_text_entry_focus=True)
        await pilot.pause()

        screen.query_one("#settings-provider-stay", Button).press()
        await pilot.pause()

        assert host.navigation_messages == []
        assert (
            screen.query_one("#settings-provider-return-continuation").display is False
        )
        replacement = ConversationSettingsReturnIntent(
            "replacement-session",
            0,
            "model",
            None,
        )
        app.pending_handoffs.stage(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN,
            replacement,
        )
        claim = app.pending_handoffs.claim(HandoffChannel.CONVERSATION_SETTINGS_RETURN)
        assert claim is not None
        assert claim.value == replacement
        app.pending_handoffs.release(claim)


@pytest.mark.asyncio
@private_profile_test
async def test_sync_rows_recompose_mid_navigation_still_focuses_target_field(request):
    """task-290: a sync-rows landing used to recompose the screen between a
    navigation focus intent and its deferred set_focus processing,
    destroying the target and dropping focus. The pending-intent mechanism
    re-issues the focus against the fresh children."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {"openai": {"api_key_env_var": "OPENAI_API_KEY"}}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        screen.apply_navigation_context(
            {
                "category": SettingsCategoryId.PROVIDERS_MODELS.value,
                "provider": "openai",
                "model": "gpt-4.1",
                "field": "api_key",
            }
        )
        # Deterministic interleave: land a sync-rows apply (fresh values ->
        # recompose) while the navigation focus is still in flight.
        screen._apply_sync_rows(
            (("Active server profile", "interleaved-value"),),
            (("Manual sync status", "interleaved"),),
        )
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()

        api_key = screen.query_one("#settings-provider-api-key", Input)
        assert api_key.has_focus


@pytest.mark.asyncio
@private_profile_test
async def test_settings_navigation_context_preselection_does_not_create_provider_draft(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)

        screen.apply_navigation_context(
            {
                "category": SettingsCategoryId.PROVIDERS_MODELS.value,
                "provider": "huggingface",
                "model": "meta-llama/test-model",
            }
        )
        await _wait_for_settings_value(
            screen,
            pilot,
            "#settings-provider-value",
            "huggingface",
            Select,
        )
        await _wait_for_settings_value(
            screen,
            pilot,
            "#settings-model-value",
            "meta-llama/test-model",
            Input,
        )

        assert (
            screen.query_one("#settings-provider-value", Select).value == "huggingface"
        )
        assert (
            screen.query_one("#settings-model-value", Input).value
            == "meta-llama/test-model"
        )
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.PROVIDERS_MODELS
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_navigation_context_preserves_existing_provider_draft_values(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        draft = SettingsDraft(category=SettingsCategoryId.PROVIDERS_MODELS)
        draft.set_value(
            "endpoint", "https://api.example/v1", "https://draft.example/v1"
        )
        draft.set_value("credential_env_var", "OPENAI_API_KEY", "DRAFT_PROVIDER_KEY")
        draft.set_value("model_profile_temperature", "", 0.4)
        screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] = draft

        screen.apply_navigation_context(
            {
                "category": SettingsCategoryId.PROVIDERS_MODELS.value,
                "provider": "huggingface",
                "model": "meta-llama/test-model",
            }
        )
        await pilot.pause()

        preserved_draft = screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS]
        assert preserved_draft.values["endpoint"] == "https://draft.example/v1"
        assert preserved_draft.values["credential_env_var"] == "DRAFT_PROVIDER_KEY"
        assert preserved_draft.values["model_profile_temperature"] == 0.4


@pytest.mark.asyncio
@private_profile_test
async def test_settings_navigation_provider_context_tolerates_missing_provider_values(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.PROVIDERS_MODELS.value)
        await pilot.pause()
        # task-15270: this patched `_provider_setting_values`, which
        # `_apply_navigation_provider_context` does not read -- it calls
        # `_provider_setting_values_mapping()`. The stub was therefore dead,
        # and the "missing provider values" premise was supplied for free by
        # the old empty test config rather than by the test. Patch the seam
        # production actually reads.
        # task-15270. Two things were wrong here, both masked by the old
        # empty-config harness. (1) The stub patched
        # `_provider_setting_values`, which this path does not read -- it
        # calls `_provider_setting_values_mapping()` -- so the stub was dead.
        # (2) The `== ""` assertion encoded "no model is available for this
        # provider", which was never arranged by the test: it was a side
        # effect of a config with no provider catalog at all. With a real
        # config the field repopulates from huggingface's own models, which
        # is the correct behaviour.
        monkeypatch.setattr(screen, "_provider_setting_values_mapping", lambda: {})
        model_before = screen.query_one("#settings-model-value", Input).value

        # The claim this test actually defends: a provider preselect whose
        # settings lookup yields nothing still switches provider and does not
        # strand the previous provider's model in the field.
        screen._apply_navigation_provider_context("huggingface")
        await pilot.pause()

        assert (
            screen.query_one("#settings-provider-value", Select).value == "huggingface"
        )
        assert model_before == "qwen"
        assert screen.query_one("#settings-model-value", Input).value != model_before


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_keyless_local_provider_does_not_report_missing_env_var(
    request,
):
    app = _build_test_app()
    app.chat_api_provider_value = "OpenAI"
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen"}
    app.app_config["api_settings"] = {
        "llama_cpp": {
            "api_url": "http://127.0.0.1:9099/v1",
            "api_key_env_var": "LLAMA_CPP_API_KEY",
        }
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.PROVIDERS_MODELS,
            expected_text="this provider needs no key",
        )
        text = _visible_text(screen)

        # TASK-33007.2, rewritten on purpose: the API key row says it.
        assert "this provider needs no key" in text
        assert (
            str(screen.query_one("#settings-provider-key-status", Static).renderable)
            == "not required"
        )
        assert "LLAMA_CPP_API_KEY=missing" not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_openai_endpoint_placeholder_uses_provider_context(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {"openai": {"api_key_env_var": "OPENAI_API_KEY"}}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)

        assert endpoint.value == ""
        assert endpoint.placeholder == "https://api.openai.com/v1"
        assert "127.0.0.1:9099" not in endpoint.placeholder


def test_settings_endpoint_display_breaks_browser_autolinks_without_mutating_value():
    # TASK-33001.7: this is the textual-web display only; a native terminal
    # paints the raw URL (Tests/UI/test_settings_url_input.py covers both).
    endpoint = "http://localhost:8000/v1/chat/completions"

    display_value = settings_screen_module._textual_web_safe_url_display(endpoint)

    assert "http://" not in display_value
    assert display_value.replace("\u200b", "") == endpoint


def test_settings_endpoint_display_index_maps_url_break_boundaries_to_visible_colon():
    assert (
        settings_screen_module._textual_web_safe_url_display_index(
            "http://localhost:8000", len("http")
        )
        == len("http") + 1
    )
    assert (
        settings_screen_module._textual_web_safe_url_display_index(
            "https://api.example.com", len("https")
        )
        == len("https") + 1
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_endpoint_uses_url_safe_input_for_url_values(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "local_llm", "model": "local-model"}
    app.app_config["api_settings"] = {
        "local_llm": {"api_url": "http://localhost:8000/v1/chat/completions"}
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)

        assert isinstance(endpoint, settings_screen_module.SettingsURLInput)
        assert endpoint.value == "http://localhost:8000/v1/chat/completions"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_guided_save_revert_enable_only_when_dirty(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
        "streaming": True,
        "temperature": 0.7,
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert screen.query_one("#settings-revert-category", Button).disabled is True
        assert "Guided edits: change a field first." in _visible_text(screen)

        model = screen.query_one("#settings-model-value", Input)
        model.value = "gpt-4.1-mini"
        screen.handle_model_value_changed(Input.Changed(model, model.value))

        assert screen.query_one("#settings-save-category", Button).disabled is False
        assert screen.query_one("#settings-revert-category", Button).disabled is False
        assert "Guided edits: Save or Revert changes." in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_redacts_secrets(request, monkeypatch):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {"openai": {"api_key_env_var": "OPENAI_API_KEY"}}
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-token")
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        await _click_scrolled_settings_button(screen, pilot, "#settings-test-provider")
        await _wait_for_settings_text(screen, pilot, "from env var OPENAI_API_KEY")
        text = _visible_text(screen)

        assert dict(_provider_test_rows_of(screen._provider_test_result))["Key"] == (
            "from env var OPENAI_API_KEY · present, not verified"
        )
        assert "sk-" not in text


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_settings_provider_category_saves_provider_defaults_without_sampling(
    monkeypatch,
):
    # TASK-15512: real-app mount + guarded config loader under the per-test
    # sandbox trips the config-participant admission; keep the
    # collection-time profile (TASK-32873 per-node enrollment).
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
        "streaming": True,
        "temperature": 0.7,
    }
    # TASK-1310: task-648 (d15882398) removed the chat_api_provider_value
    # reactive from TldwCli entirely (provider resolution now reads
    # persisted chat_defaults directly, not an app-instance reactive), so
    # this asserts against app_config instead of the removed attribute.
    assert app.app_config["chat_defaults"]["provider"] == "OpenAI"
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider = screen.query_one("#settings-provider-value", Select)
        provider.value = "llama_cpp"
        screen.handle_provider_value_changed(Select.Changed(provider, "llama_cpp"))
        screen.query_one("#settings-model-value", Input).value = "qwen"

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["chat_defaults"] == {"provider": "llama_cpp", "model": "qwen"}
    assert app.app_config["chat_defaults"] == {
        "provider": "llama_cpp",
        "model": "qwen",
        "streaming": True,
        "temperature": 0.7,
    }
    assert app.app_config["chat_defaults"]["provider"] == "llama_cpp"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_saves_selected_model_profile(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
        "streaming": True,
        "temperature": 0.7,
    }
    app.app_config["api_settings"] = {
        "openai": {
            "model_defaults": {
                "gpt-4.1": {
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "streaming": True,
                },
            },
        },
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        screen.query_one("#settings-model-profile-temperature", Input).value = "0.2"
        screen.query_one("#settings-model-profile-top-p", Input).value = "0.88"
        screen.query_one("#settings-model-profile-streaming", Select).value = "false"
        # TASK-33002.6: the fallbacks live in the rail's Console Behavior.
        # TASK-33007.5, rewritten on purpose: that sentence is gone; a blank
        # row's Source word names Console Behavior, and the open section's
        # title names the pair these defaults belong to.
        assert (
            str(screen.query_one("#settings-generation-defaults", Collapsible).title)
            == "Model defaults · OpenAI · gpt-4.1"
        )

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["api_settings.openai"]["model_defaults"] == {
        "gpt-4.1": {
            "temperature": 0.2,
            "top_p": 0.88,
            "streaming": False,
        },
    }
    assert set(sections) == {"api_settings.openai"}
    assert set(sections["api_settings.openai"]) == {"model_defaults"}
    assert _deletes == {}
    assert app.app_config["chat_defaults"] == {
        "provider": "OpenAI",
        "model": "gpt-4.1",
        "streaming": True,
        "temperature": 0.7,
    }
    assert app.app_config["api_settings"]["openai"] == {
        "model_defaults": {
            "gpt-4.1": {
                "temperature": 0.2,
                "top_p": 0.88,
                "streaming": False,
            }
        }
    }
    assert app.app_config["api_settings"]["openai"]["model_defaults"]["gpt-4.1"] == {
        "temperature": 0.2,
        "top_p": 0.88,
        "streaming": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["mistral", "mistralai"])
@private_profile_test
async def test_settings_saves_each_mistral_entry_to_its_distinct_owner(
    request, monkeypatch, provider
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    app.app_config["api_settings"] = {
        "mistral": {
            "api_base_url": "https://legacy.mistral.example/v1",
            "model": "legacy-model",
            "api_key_env_var": "MISTRAL_LEGACY_KEY",
        },
        "mistralai": {
            "api_base_url": "https://catalog.mistral.example/v1",
            "model": "catalog-model",
            "api_key_env_var": "MISTRALAI_KEY",
        },
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider_select = screen.query_one("#settings-provider-value", Select)
        provider_select.value = provider
        screen.handle_provider_value_changed(Select.Changed(provider_select, provider))
        screen.query_one("#settings-model-value", Input).value = f"{provider}-new"

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["chat_defaults"] == {
        "provider": provider,
        "model": f"{provider}-new",
    }
    assert sections[f"api_settings.{provider}"]["model"] == f"{provider}-new"
    other = "mistralai" if provider == "mistral" else "mistral"
    assert f"api_settings.{other}" not in sections


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_saves_openai_generation_profile(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "o3"}
    app.app_config["api_settings"] = {"openai": {"model_defaults": {"o3": {}}}}
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        values = {
            "#settings-model-profile-temperature": "0.3",
            "#settings-model-profile-top-p": "0.86",
            "#settings-model-profile-min-p": "0.04",
            "#settings-model-profile-top-k": "42",
            "#settings-model-profile-max-tokens": "2048",
            "#settings-model-profile-seed": "123",
            "#settings-model-profile-presence-penalty": "0.2",
            "#settings-model-profile-frequency-penalty": "0.3",
            "#settings-model-profile-thinking-budget-tokens": "4096",
        }
        for selector, value in values.items():
            screen.query_one(selector, Input).value = value
        select_values = {
            "#settings-model-profile-reasoning-effort": "high",
            "#settings-model-profile-reasoning-summary": "auto",
            "#settings-model-profile-verbosity": "medium",
            "#settings-model-profile-thinking-effort": "high",
            "#settings-model-profile-streaming": "false",
        }
        for selector, value in select_values.items():
            screen.query_one(selector, Select).value = value

        # task-189: gated groups collapse to one summary line; dead rows hide.
        # TASK-33001.2: OpenAI's request carries no min_p or top_k either.
        # TASK-33007.5, rewritten on purpose: the names are Chat settings'
        # line, listed inside the Sampling disclosure.
        assert (
            str(
                screen.query_one(
                    "#settings-provider-generation-support", Static
                ).renderable
            )
            == "OpenAI does not accept: Min P, Top K, Thinking, Thinking budget."
        )
        assert (
            screen.query_one("#settings-model-profile-thinking-effort", Select).disabled
            is True
        )
        assert (
            screen.query_one(
                "#settings-model-profile-thinking-budget-tokens", Input
            ).disabled
            is True
        )
        assert screen.query_one(
            "#settings-model-profile-thinking-effort-row"
        ).has_class("settings-gated-profile-hidden")
        assert not screen.query_one(
            "#settings-model-profile-reasoning-effort-row"
        ).has_class("settings-gated-profile-hidden")

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["api_settings.openai"]["model_defaults"] == {
        "o3": {
            "temperature": 0.3,
            "top_p": 0.86,
            "max_tokens": 2048,
            "seed": 123,
            "presence_penalty": 0.2,
            "frequency_penalty": 0.3,
            "reasoning_effort": "high",
            "reasoning_summary": "auto",
            "verbosity": "medium",
            "streaming": False,
        },
    }


@pytest.mark.asyncio
@private_profile_test
def test_settings_enum_select_value_takes_only_an_exact_option(request):
    screen = SettingsScreen(_build_test_app())

    # Task 7 review round 4: a hand-edited "High" is no option. A new chat
    # takes "High" as written, so showing "high" said something false; the
    # row names the saved value instead (as Console Behavior's fallbacks do).
    assert (
        screen._select_option_value(
            "High", settings_screen_module.REASONING_EFFORT_SELECT_OPTIONS
        )
        is Select.NULL
    )
    assert (
        screen._select_option_value(
            " high ", settings_screen_module.REASONING_EFFORT_SELECT_OPTIONS
        )
        == "high"
    )
    # Unknown saved values clamp to blank instead of raising at the widget.
    assert (
        screen._select_option_value(
            "extreme", settings_screen_module.REASONING_EFFORT_SELECT_OPTIONS
        )
        is Select.NULL
    )
    assert (
        screen._select_option_value(
            "", settings_screen_module.REASONING_EFFORT_SELECT_OPTIONS
        )
        is Select.NULL
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_profile_enum_select_shows_only_exact_saved_values(request):
    """Task 7 review round 4: neither hand edit is an option, so both Selects
    are blank and both rows name the value a new chat still takes."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {
            "model_defaults": {
                "gpt-4.1": {"reasoning_effort": "High", "verbosity": "extreme"},
            }
        }
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        for field, saved in (("reasoning-effort", "High"), ("verbosity", "extreme")):
            selector = f"#settings-model-profile-{field}"
            assert screen.query_one(selector, Select).value is Select.NULL
            assert (
                str(screen.query_one(f"{selector}-source", Static).renderable),
                str(screen.query_one(f"{selector}-help", Static).renderable),
            ) == ("model default", f"saved '{saved}' is not a choice")


@pytest.mark.asyncio
@private_profile_test
def test_settings_generation_controls_allow_openai_none_reasoning_effort(request):
    screen = SettingsScreen(_build_test_app())

    assert screen._normalise_model_profile_reasoning_effort("none") == "none"
    assert "none" in settings_screen_module.REASONING_EFFORT_SELECT_OPTIONS


@pytest.mark.asyncio
@private_profile_test
def test_settings_generation_controls_allow_anthropic_max_thinking_effort(request):
    screen = SettingsScreen(_build_test_app())

    assert screen._normalise_model_profile_thinking_effort("max") == "max"
    assert "max" in settings_screen_module.THINKING_EFFORT_SELECT_OPTIONS


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_saves_anthropic_thinking_profile(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "Anthropic",
        "model": "claude-opus-4-7",
    }
    # TASK-33001.2 AC#9: a Min P saved before stays untouched by the save.
    app.app_config["api_settings"] = {
        "anthropic": {"model_defaults": {"claude-opus-4-7": {"min_p": 0.05}}},
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        values = {
            "#settings-model-profile-max-tokens": "12000",
            "#settings-model-profile-thinking-budget-tokens": "4096",
        }
        for selector, value in values.items():
            screen.query_one(selector, Input).value = value
        select_values = {
            "#settings-model-profile-reasoning-effort": "high",
            "#settings-model-profile-reasoning-summary": "auto",
            "#settings-model-profile-verbosity": "medium",
            "#settings-model-profile-thinking-effort": "xhigh",
            "#settings-model-profile-streaming": "false",
        }
        for selector, value in select_values.items():
            screen.query_one(selector, Select).value = value

        # task-189: gated groups collapse to one summary line; dead rows hide.
        # TASK-33001.2: Anthropic's request carries no Min P, Seed or
        # penalties, and Opus 4.7 rejects a fixed thinking budget.
        # TASK-33007.5, rewritten on purpose: the names are Chat settings'
        # line, listed inside the Sampling disclosure.
        assert str(
            screen.query_one("#settings-provider-generation-support", Static).renderable
        ) == (
            "Anthropic does not accept: Min P, Seed, Presence penalty, Frequency "
            "penalty, Reasoning effort, Reasoning summary, Verbosity, Thinking "
            "budget."
        )
        for row_id in (
            "#settings-model-profile-min-p-row",
            "#settings-model-profile-seed-row",
            "#settings-model-profile-presence-penalty-row",
            "#settings-model-profile-frequency-penalty-row",
            "#settings-model-profile-thinking-budget-tokens-row",
        ):
            assert screen.query_one(row_id).has_class(
                "settings-gated-profile-hidden"
            ), row_id
        assert (
            screen.query_one(
                "#settings-model-profile-reasoning-effort", Select
            ).disabled
            is True
        )
        assert (
            screen.query_one(
                "#settings-model-profile-reasoning-summary", Select
            ).disabled
            is True
        )
        assert (
            screen.query_one("#settings-model-profile-verbosity", Select).disabled
            is True
        )
        assert screen.query_one(
            "#settings-model-profile-reasoning-effort-row"
        ).has_class("settings-gated-profile-hidden")
        assert not screen.query_one(
            "#settings-model-profile-thinking-effort-row"
        ).has_class("settings-gated-profile-hidden")

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["api_settings.anthropic"]["model_defaults"] == {
        "claude-opus-4-7": {
            "min_p": 0.05,
            "max_tokens": 12000,
            "thinking_effort": "xhigh",
            "streaming": False,
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model"), [("moonshot", "kimi-k3"), ("zai", "glm-5.2")]
)
@private_profile_test
async def test_settings_provider_category_saves_moonshot_and_zai_reasoning_effort(
    request, monkeypatch, provider, model
):
    """TASK-33001.2: the Settings form reader used to blank reasoning effort
    for every provider but OpenAI, so a Moonshot or Z.ai reasoning default
    shown and edited in Settings was never saved. Both requests carry it for
    reasoning-capable models, so the save now keeps it."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": provider, "model": model}
    app.app_config["api_settings"] = {provider: {"model_defaults": {model: {}}}}
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        effort = screen.query_one("#settings-model-profile-reasoning-effort", Select)
        assert effort.disabled is False
        assert not screen.query_one(
            "#settings-model-profile-reasoning-effort-row"
        ).has_class("settings-gated-profile-hidden")
        effort.value = "high"
        await pilot.pause()

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    saved = sections[f"api_settings.{provider}"]["model_defaults"][model]
    assert saved["reasoning_effort"] == "high"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field_id", "value", "message"),
    (
        (
            "#settings-model-profile-temperature",
            "2.1",
            "Temperature must be between 0.0 and 2.0.",
        ),
        ("#settings-model-profile-top-p", "1.1", "Top P must be between 0.0 and 1.0."),
    ),
)
@private_profile_test
async def test_settings_provider_category_rejects_out_of_range_model_profile(
    request,
    monkeypatch,
    field_id,
    value,
    message,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {"openai": {"model_defaults": {}}}
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        screen.query_one(field_id, Input).value = value

        await pilot.click("#settings-save-category")

        assert message in _visible_text(screen)

    assert mutations == []
    assert app.app_config["api_settings"]["openai"]["model_defaults"] == {}


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_streaming_and_enums_prevent_invalid_input(
    request,
    monkeypatch,
):
    """task-1344: streaming and closed-enum profile fields are Select widgets
    constrained to their allowed values, so invalid input is impossible by
    construction (previously typed strings rejected only at save)."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {"openai": {"model_defaults": {}}}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        streaming = screen.query_one("#settings-model-profile-streaming", Select)
        streaming_values = {
            str(option[1])
            for option in streaming._options
            if option[1] is not Select.NULL
        }
        assert streaming_values == {"true", "false"}
        assert any(option[1] is Select.NULL for option in streaming._options)

        enum_expectations = {
            "#settings-model-profile-reasoning-effort": set(
                settings_screen_module.REASONING_EFFORT_SELECT_OPTIONS
            ),
            "#settings-model-profile-reasoning-summary": set(
                settings_screen_module.REASONING_SUMMARY_SELECT_OPTIONS
            ),
            "#settings-model-profile-verbosity": set(
                settings_screen_module.VERBOSITY_SELECT_OPTIONS
            ),
        }
        for selector, expected_values in enum_expectations.items():
            select = screen.query_one(selector, Select)
            assert any(option[1] is Select.NULL for option in select._options), selector
            assert {
                str(option[1])
                for option in select._options
                if option[1] is not Select.NULL
            } == expected_values

        # Console-side booleans/enums use the same constrained widgets.
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        # TASK-33007.7, rewritten on purpose: global streaming is the model
        # default's Select family -- On/Off only, with nothing to inherit.
        console_streaming = screen.query_one(
            "#settings-console-default-streaming", Select
        )
        assert [value for _label, value in console_streaming._options] == [
            "true",
            "false",
        ]
        console_enums = {
            "#settings-console-default-reasoning-effort": set(
                settings_screen_module.REASONING_EFFORT_SELECT_OPTIONS
            ),
            "#settings-console-default-reasoning-summary": set(
                settings_screen_module.REASONING_SUMMARY_SELECT_OPTIONS
            ),
            "#settings-console-default-verbosity": set(
                settings_screen_module.VERBOSITY_SELECT_OPTIONS
            ),
            "#settings-console-default-thinking-effort": set(
                settings_screen_module.THINKING_EFFORT_SELECT_OPTIONS
            ),
        }
        for selector, expected_values in console_enums.items():
            select = screen.query_one(selector, Select)
            assert {
                str(option[1])
                for option in select._options
                if option[1] is not Select.NULL
            } == expected_values


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_model_switch_loads_selected_model_profile(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {
            "model_defaults": {
                "gpt-4.1": {"temperature": 0.2, "top_p": 0.8, "streaming": True},
                "gpt-4.1-mini": {"temperature": 0.45, "top_p": 0.9, "streaming": False},
            },
        },
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        assert (
            screen.query_one("#settings-model-profile-temperature", Input).value
            == "0.2"
        )
        model = screen.query_one("#settings-model-value", Input)
        model.value = "gpt-4.1-mini"
        screen.handle_model_value_changed(Input.Changed(model, "gpt-4.1-mini"))

        assert (
            screen.query_one("#settings-model-profile-temperature", Input).value
            == "0.45"
        )
        assert screen.query_one("#settings-model-profile-top-p", Input).value == "0.9"
        assert (
            screen.query_one("#settings-model-profile-streaming", Select).value
            == "false"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_model_profile_none_values_render_as_blank_inputs(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {
            "model_defaults": {
                "gpt-4.1": {"temperature": None, "top_p": None, "streaming": None},
            },
        },
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        assert (
            screen.query_one("#settings-model-profile-temperature", Input).value == ""
        )
        assert screen.query_one("#settings-model-profile-top-p", Input).value == ""
        assert (
            screen.query_one("#settings-model-profile-streaming", Select).value
            is Select.NULL
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_model_switch_does_not_save_unedited_profile(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {
            "model_defaults": {
                "gpt-4.1": {"temperature": 0.2, "top_p": 0.8, "streaming": True},
                "gpt-4.1-mini": {"temperature": 0.45, "top_p": 0.9, "streaming": False},
            },
        },
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        model = screen.query_one("#settings-model-value", Input)
        model.value = "gpt-4.1-mini"
        screen.handle_model_value_changed(Input.Changed(model, "gpt-4.1-mini"))

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["chat_defaults"] == {
        "provider": "openai",
        "model": "gpt-4.1-mini",
    }
    assert "model_defaults" not in sections["api_settings.openai"]


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_does_not_save_unedited_effective_defaults(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.chat_api_provider_value = "OpenAI"
    app.chat_api_model_value = "gpt-4.1"
    app.app_config["chat_defaults"] = {}
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        await pilot.click("#settings-save-category")

    assert mutations == []
    assert app.app_config["chat_defaults"] == {}


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_saves_exact_provider_model_pair(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
        "streaming": True,
        "temperature": 0.7,
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        screen.query_one("#settings-model-value", Input).value = "gpt-4.1-mini"

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["chat_defaults"] == {
        "provider": "openai",
        "model": "gpt-4.1-mini",
    }
    assert app.app_config["chat_defaults"] == {
        "provider": "openai",
        "model": "gpt-4.1-mini",
        "streaming": True,
        "temperature": 0.7,
    }


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_saves_llamacpp_endpoint(request, monkeypatch):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "llama_cpp",
        "model": "model-a",
        "streaming": True,
        "temperature": 0.7,
    }
    app.app_config["api_settings"] = {
        "llama_cpp": {"api_url": "http://127.0.0.1:8080/v1"}
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.PROVIDERS_MODELS,
            selector="#settings-provider-endpoint-value",
        )

        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        assert endpoint.value == "http://127.0.0.1:8080/v1"
        endpoint.value = "http://127.0.0.1:9099/v1"

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["api_settings.llama_cpp"]["api_url"] == ("http://127.0.0.1:9099")
    assert (
        app.app_config["api_settings"]["llama_cpp"]["api_url"]
        == "http://127.0.0.1:9099"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_preserves_existing_endpoint_key(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
        "streaming": True,
        "temperature": 0.7,
    }
    app.app_config["api_settings"] = {
        "openai": {"api_base_url": "https://api.openai.com/v1"}
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        assert endpoint.value == "https://api.openai.com/v1"
        endpoint.value = "https://proxy.example.com/v1"

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["api_settings.openai"]["api_base_url"] == (
        "https://proxy.example.com/v1"
    )
    assert (
        app.app_config["api_settings"]["openai"]["api_base_url"]
        == "https://proxy.example.com/v1"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_save_button_works_with_endpoint_input_focus(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
        "streaming": True,
        "temperature": 0.7,
    }
    app.app_config["api_settings"] = {
        "openai": {"api_base_url": "https://api.openai.com/v1"}
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        endpoint.focus()
        endpoint.value = "https://proxy.example.com/v1"
        await pilot.pause()

        screen.handle_save_category(
            Button.Pressed(screen.query_one("#settings-save-category", Button))
        )
        await pilot.pause()

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["api_settings.openai"]["api_base_url"] == (
        "https://proxy.example.com/v1"
    )
    assert (
        app.app_config["api_settings"]["openai"]["api_base_url"]
        == "https://proxy.example.com/v1"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_saves_credential_env_var(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    app.app_config["api_settings"] = {"openai": {"api_key_env_var": "OPENAI_API_KEY"}}
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        env_var = screen.query_one("#settings-provider-credential-env-var", Input)
        assert env_var.value == "OPENAI_API_KEY"
        env_var.value = "CHATBOOK_OPENAI_API_KEY"
        screen.handle_provider_credential_env_var_changed(
            Input.Changed(env_var, env_var.value)
        )

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["api_settings.openai"]["api_key_env_var"] == (
        "CHATBOOK_OPENAI_API_KEY"
    )
    assert app.app_config["api_settings"]["openai"]["api_key_env_var"] == (
        "CHATBOOK_OPENAI_API_KEY"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_renders_local_api_key_setup_without_revealing_secret(
    request,
):
    app = _build_test_app()
    fake_key = "sk-test-visible-redaction-source"
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    app.app_config["api_settings"] = {
        "openai": {"api_key_env_var": "OPENAI_API_KEY", "api_key": fake_key}
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        api_key = screen.query_one("#settings-provider-api-key", Input)
        assert getattr(api_key, "password", False) is True
        assert api_key.value == ""
        text = _visible_text(screen)
        assert "API key" in text
        # TASK-33007.2, rewritten on purpose: the API key row's Source word.
        assert "saved in config" in text.lower()
        assert fake_key not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_saves_and_clears_local_api_key(
    request, monkeypatch
):
    from tldw_chatbook.UI.Settings_Modules.providers_models_card import (
        API_KEY_CLEAR_KEY,
    )

    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    app.app_config["api_settings"] = {"openai": {"api_key_env_var": "OPENAI_API_KEY"}}
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        api_key = screen.query_one("#settings-provider-api-key", Input)
        api_key.value = "sk-test-new-local-key"
        screen.handle_provider_api_key_changed(Input.Changed(api_key, api_key.value))
        await pilot.click("#settings-save-category")

        assert len(mutations) == 1
        assert mutations[0][0]["api_settings.openai"]["api_key"] == (
            "sk-test-new-local-key"
        )
        assert (
            app.app_config["api_settings"]["openai"]["api_key"]
            == "sk-test-new-local-key"
        )

        await pilot.pause()
        clear_button = screen.query_one("#settings-provider-api-key-clear", Button)
        assert clear_button.disabled is False
        # TASK-33007.2 (owner ruling 2026-10-04), rewritten on purpose: Clear
        # is not a Tab stop; its key on the API key field presses it. Which
        # key is test_settings_connect_key_rows.py's to pin.
        screen.query_one("#settings-provider-api-key", Input).focus()
        await pilot.pause()
        await pilot.press(API_KEY_CLEAR_KEY)
        await pilot.pause()
        draft = screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS]
        assert draft.values["api_key"] == ""
        await pilot.click("#settings-save-category")

    assert len(mutations) == 2
    assert "api_key" in mutations[1][1]["api_settings.openai"]
    assert "api_key" not in app.app_config["api_settings"]["openai"]


def test_settings_provider_api_key_validation_rejects_placeholder_values():
    assert (
        provider_readiness_module.validate_provider_api_key("<API_KEY_HERE>") is False
    )
    assert (
        provider_readiness_module.validate_provider_api_key("sk-test-real-key") is True
    )
    assert SettingsScreen._validate_provider_api_key("<API_KEY_HERE>") == (
        "API key looks like a placeholder; paste a real key."
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_rejects_invalid_credential_env_var(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    app.app_config["api_settings"] = {"openai": {"api_key_env_var": "OPENAI_API_KEY"}}
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        env_var = screen.query_one("#settings-provider-credential-env-var", Input)
        env_var.value = "OPENAI_API_KEY;rm"
        screen.handle_provider_credential_env_var_changed(
            Input.Changed(env_var, env_var.value)
        )

        await pilot.click("#settings-save-category")
        text = _visible_text(screen)

        # Rewritten on purpose (review of #3057, ruling C4): the field is "Env var".
        assert "Env var must be a variable's name" in text

    assert mutations == []
    assert (
        app.app_config["api_settings"]["openai"]["api_key_env_var"] == "OPENAI_API_KEY"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_updates_existing_non_normalized_provider_section(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
    }
    app.app_config["api_settings"] = {
        "OpenAI": {
            "api_base_url": "https://api.openai.com/v1",
            "api_key_env_var": "OPENAI_API_KEY",
        }
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        assert endpoint.value == "https://api.openai.com/v1"
        endpoint.value = "https://proxy.example.com/v1"

        env_var = screen.query_one("#settings-provider-credential-env-var", Input)
        assert env_var.value == "OPENAI_API_KEY"
        env_var.value = "CHATBOOK_OPENAI_API_KEY"

        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, _deletes = mutations[0]
    assert sections["api_settings.OpenAI"]["api_base_url"] == (
        "https://proxy.example.com/v1"
    )
    assert sections["api_settings.OpenAI"]["api_key_env_var"] == (
        "CHATBOOK_OPENAI_API_KEY"
    )
    assert "openai" not in app.app_config["api_settings"]
    assert app.app_config["api_settings"]["OpenAI"] == {
        "api_base_url": "https://proxy.example.com/v1",
        "model": "gpt-4.1",
        "api_key_env_var": "CHATBOOK_OPENAI_API_KEY",
        "credential_source": "environment",
    }


_STORED_KEY_CANARY = "sk-settings-stored-canary-33001"
_ENV_KEY_CANARY = "sk-settings-env-canary-33001"
# Resolves (resolve_provider_credential only strips and screens placeholders)
# but is over the setup builder's 8192-char limit for a newly entered key.
_OVER_LIMIT_STORED_KEY = "sk-settings-over-limit-33001-" + "x" * 8200

# TASK-33002.3 (ADR-095 D1): rewritten on purpose from "Provider settings saved."
_PROVIDER_SAVED_WITH_SCOPE = (
    "Provider settings saved: new chats and open chats nobody has used yet "
    "take them; chats with work keep their own settings (change them in "
    "Console with Alt+M)."
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "stored_key", "persisted_source", "env_key", "action"),
    [
        ("openai", _STORED_KEY_CANARY, None, None, "model"),
        ("openai", _STORED_KEY_CANARY, None, _ENV_KEY_CANARY, "model"),
        ("openai", _OVER_LIMIT_STORED_KEY, None, None, "model"),
        ("openai", _STORED_KEY_CANARY, "stored", None, "model"),
        ("openai", _STORED_KEY_CANARY, None, _ENV_KEY_CANARY, "choose-env"),
        ("openai", _STORED_KEY_CANARY, None, _ENV_KEY_CANARY, "clear-key"),
        ("openai", _STORED_KEY_CANARY, None, None, "type-key"),
        ("llama_cpp", None, None, None, "model"),
    ],
    ids=[
        "legacy-keyed-env-unset",
        "legacy-keyed-env-set",
        "legacy-keyed-over-limit",
        "explicit-stored-template-name",
        "explicit-env-choice",
        "explicit-key-clear",
        "explicit-key-typed",
        "keyless-legacy",
    ],
)
@private_profile_test
async def test_settings_model_save_keeps_the_stored_key_that_resolves(
    request, monkeypatch, provider, stored_key, persisted_source, env_key, action
):
    """TASK-33001.13: a save that touches no credential field keeps the key.

    The shipped template names an env var for every provider and Settings
    prefills it, so a model-only save used to write ``credential_source =
    "environment"`` and delete a stored ``api_key`` that was resolving. ADR-012
    (2026-09-19) ranks the stored key above that env var. The real writer runs
    on this private profile's TLDW_CONFIG_PATH; the spy only records. The
    explicit rows (choose env var, clear, type) keep their dev behaviour; the
    keyless row records "none" per TASK-33001.7. The over-limit row (Qodo on
    PR #2847) holds a key the resolver accepts but the builder would reject as
    a new entry: the untouched key is kept verbatim, not revalidated, so the
    save succeeds.

    Args:
        request: Pytest request; ``private_profile_test`` runs this test in a
            child pytest on a fresh HOME, XDG dirs and TLDW_CONFIG_PATH.
        monkeypatch: Sets or clears the provider's env vars and installs the
            delegating writer spy.
        provider: Provider table to seed and save: ``"openai"`` (keyed rows)
            or ``"llama_cpp"`` (the keyless row).
        stored_key: The ``api_key`` seeded into the provider table, or None
            for no stored key.
        persisted_source: An explicit ``credential_source`` to seed, or None
            for a legacy section with no recorded decision.
        env_key: Value exported as the template's env var (and as
            ``CHATBOOK_OPENAI_API_KEY``), or None to leave both unset.
        action: The one edit before Save: ``"model"`` (model only),
            ``"choose-env"`` (type an env-var name), ``"clear-key"`` (press
            Clear saved key) or ``"type-key"`` (type a new key).
    """
    import os

    from tldw_chatbook.Chat.provider_readiness import (
        get_provider_readiness,
        resolve_provider_credential,
    )

    config_path = await asyncio.to_thread(_private_config_path)
    template_env = {"openai": "OPENAI_API_KEY", "llama_cpp": "LLAMA_CPP_API_KEY"}[
        provider
    ]
    monkeypatch.delenv("CHATBOOK_OPENAI_API_KEY", raising=False)
    if env_key is None:
        monkeypatch.delenv(template_env, raising=False)
    else:
        monkeypatch.setenv(template_env, env_key)
        monkeypatch.setenv("CHATBOOK_OPENAI_API_KEY", env_key)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    seed: dict[str, object] = {}
    if stored_key is not None:
        seed["api_key"] = stored_key
    if persisted_source is not None:
        seed["credential_source"] = persisted_source
    if seed:
        assert config_module.apply_settings_mutation_to_cli_config(
            {f"api_settings.{provider}": seed}
        ).file_replaced
    runtime = config_module.load_cli_config_and_ensure_existence(force_reload=True)
    section = tomllib.loads(
        await asyncio.to_thread(config_path.read_text, encoding="utf-8")
    )["api_settings"][provider]
    assert section["api_key_env_var"] == template_env
    assert section.get("api_key") == stored_key
    before = resolve_provider_credential(provider, section, environ=os.environ)
    readiness_before = get_provider_readiness(provider, runtime).api_key_source

    real_apply = provider_persistence_module.apply_settings_mutation_to_cli_config
    writes: list[tuple[dict, dict]] = []

    def spy(section_values, **kwargs):
        writes.append(
            (deepcopy(dict(section_values)), dict(kwargs.get("delete_keys") or {}))
        )
        return real_apply(section_values, **kwargs)

    monkeypatch.setattr(
        provider_persistence_module, "apply_settings_mutation_to_cli_config", spy
    )
    new_model = {"openai": "gpt-4.1-mini", "llama_cpp": "qwen3-coder"}[provider]
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": provider,
        "model": str(section.get("model") or ""),
    }
    app.app_config["api_settings"] = {provider: deepcopy(section)}
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        env_input = screen.query_one("#settings-provider-credential-env-var", Input)
        assert env_input.value == template_env
        if action == "model":
            model = screen.query_one("#settings-model-value", Input)
            model.value = new_model
            screen.handle_model_value_changed(Input.Changed(model, new_model))
        elif action == "choose-env":
            env_input.value = "CHATBOOK_OPENAI_API_KEY"
            screen.handle_provider_credential_env_var_changed(
                Input.Changed(env_input, env_input.value)
            )
        elif action == "clear-key":
            clear = screen.query_one("#settings-provider-api-key-clear", Button)
            assert clear.disabled is False
            screen.handle_provider_api_key_clear_pressed(Button.Pressed(clear))
        else:
            api_key = screen.query_one("#settings-provider-api-key", Input)
            api_key.value = "sk-settings-typed-canary-33001"
            screen.handle_provider_api_key_changed(
                Input.Changed(api_key, api_key.value)
            )
        await pilot.pause()
        await pilot.click("#settings-save-category")
        await pilot.pause()
        # TASK-33002.3: the save result names its scope (ADR-095 D1).
        assert screen._provider_save_result == _PROVIDER_SAVED_WITH_SCOPE

    assert len(writes) == 1
    provider_deletes = writes[0][1].get(f"api_settings.{provider}", ())
    saved = tomllib.loads(
        await asyncio.to_thread(config_path.read_text, encoding="utf-8")
    )["api_settings"][provider]
    after = resolve_provider_credential(provider, saved, environ=os.environ)
    runtime = config_module.load_cli_config_and_ensure_existence(force_reload=True)
    readiness_after = get_provider_readiness(provider, runtime).api_key_source

    if action == "model" and stored_key is not None:
        assert saved["model"] == new_model
        assert "api_key" not in provider_deletes
        # Kept in place, not re-set: the untouched key is never revalidated.
        assert "api_key" not in writes[0][0][f"api_settings.{provider}"]
        assert saved["api_key"] == stored_key
        assert saved["credential_source"] == "stored"
        stored_source = f"config:api_settings.{provider}.api_key"
        assert before[:2] == after[:2] == (stored_key, stored_source)
        assert readiness_before == readiness_after == before[1]
        # A reload merges the template back in memory, restoring its env-var
        # name; the stored decision still wins at quit and after the reload,
        # even once that variable is exported.
        monkeypatch.setenv(template_env, env_key or "sk-exported-later-33001")
        assert config_module.persist_cli_config_for_shutdown()
        for config in (
            config_module.load_cli_config_and_ensure_existence(force_reload=True),
            tomllib.loads(
                await asyncio.to_thread(config_path.read_text, encoding="utf-8")
            ),
        ):
            reloaded = config["api_settings"][provider]
            resolved = resolve_provider_credential(
                provider, reloaded, environ=os.environ
            )
            assert resolved[:2] == before[:2]
    elif action == "model":
        # Keyless legacy section, no stored key. TASK-33001.7 changed this row
        # on purpose: the untyped template env-var name is not a credential
        # choice, so the save records "none" and drops the name (it used to
        # pin dev's "environment").
        assert saved["model"] == new_model
        assert saved["credential_source"] == "none"
        assert "api_key_env_var" not in saved
        assert before[:2] == after[:2] == (None, None)
        assert readiness_before == readiness_after
    elif action == "choose-env":
        assert "api_key" in provider_deletes
        assert "api_key" not in saved
        assert saved["credential_source"] == "environment"
        assert after[:2] == (env_key, "env:CHATBOOK_OPENAI_API_KEY")
    elif action == "clear-key":
        assert "api_key" in provider_deletes
        assert "api_key" not in saved
        assert saved["credential_source"] == "environment"
        assert after[:2] == (env_key, f"env:{template_env}")
    else:
        assert saved["api_key"] == "sk-settings-typed-canary-33001"
        assert saved["credential_source"] == "stored"
        assert "api_key_env_var" not in saved
        assert after[1] == f"config:api_settings.{provider}.api_key"


_LEGACY_API_SECTION_KEY = "sk-settings-legacy-api-canary-33001"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_model_save_writes_a_legacy_api_section_key_into_the_provider_table(
    request, monkeypatch
):
    """TASK-33001.15: a key that only exists under legacy ``[API]`` is saved.

    The loader copies ``[API] openai_api_key`` into ``api_settings.openai`` in
    memory, and only while ``OPENAI_API_KEY`` is unset, so Settings shows a
    stored key. A model-only save recorded ``credential_source = "stored"``
    and left the table on disk without an ``api_key``. Once the variable was
    exported readiness found no stored key while requests spent the env key.
    The save now writes the key into the table, so both resolve the stored
    key with the variable unset, set, and after the quit. The app's
    config is the real loader's and the real writer runs on this private
    profile's TLDW_CONFIG_PATH.

    Args:
        request: Pytest request; ``private_profile_test`` runs this test in a
            child pytest on a fresh HOME, XDG dirs and TLDW_CONFIG_PATH.
        monkeypatch: Clears, then exports, ``OPENAI_API_KEY``.
    """

    from tldw_chatbook.Chat.provider_readiness import get_provider_readiness

    config_path = await asyncio.to_thread(_private_config_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    assert config_module.apply_settings_mutation_to_cli_config(
        {"API": {"openai_api_key": _LEGACY_API_SECTION_KEY}}
    ).file_replaced

    def table_on_disk() -> dict:
        return tomllib.loads(config_path.read_text(encoding="utf-8"))["api_settings"][
            "openai"
        ]

    def readiness_and_send_keys() -> tuple[str | None, str | None]:
        """The key Console readiness resolves and the one a request spends."""
        runtime = config_module.load_settings(force_reload=True)
        return (
            get_provider_readiness("openai", runtime).api_key,
            runtime["openai_api"]["api_key"],
        )

    stored = (_LEGACY_API_SECTION_KEY, _LEGACY_API_SECTION_KEY)
    assert "api_key" not in table_on_disk()
    assert readiness_and_send_keys() == stored

    app = _build_test_app()
    assert app.app_config["api_settings"]["openai"]["api_key"] == (
        _LEGACY_API_SECTION_KEY
    )
    app.app_config["chat_defaults"] = {
        "provider": "openai",
        "model": str(table_on_disk().get("model") or ""),
    }
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        model = screen.query_one("#settings-model-value", Input)
        model.value = "gpt-4.1-mini"
        screen.handle_model_value_changed(Input.Changed(model, model.value))
        await pilot.pause()
        await pilot.click("#settings-save-category")
        await pilot.pause()
        assert screen._provider_save_result == _PROVIDER_SAVED_WITH_SCOPE

    assert table_on_disk()["model"] == "gpt-4.1-mini"
    assert table_on_disk()["credential_source"] == "stored"
    assert readiness_and_send_keys() == stored
    monkeypatch.setenv("OPENAI_API_KEY", _ENV_KEY_CANARY)
    assert readiness_and_send_keys() == stored
    assert table_on_disk()["api_key"] == _LEGACY_API_SECTION_KEY
    assert config_module.persist_cli_config_for_shutdown()
    assert readiness_and_send_keys() == stored


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_endpoint_validation_blocks_bad_url(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "llama_cpp",
        "model": "model-a",
        "streaming": True,
        "temperature": 0.7,
    }
    app.app_config["api_settings"] = {
        "llama_cpp": {"api_url": "http://127.0.0.1:8080/v1"}
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        screen.query_one(
            "#settings-provider-endpoint-value", Input
        ).value = "javascript:alert(1)"

        await pilot.click("#settings-save-category")
        text = _visible_text(screen)

        assert "Endpoint must start with http:// or https://" in text

    assert mutations == []
    assert (
        app.app_config["api_settings"]["llama_cpp"]["api_url"]
        == "http://127.0.0.1:8080/v1"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_endpoint_save_blocks_blank_provider(
    request, monkeypatch
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "",
        "model": "model-a",
        "streaming": True,
        "temperature": 0.7,
    }
    app.app_config["api_settings"] = {}
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider = screen.query_one("#settings-provider-value", Select)
        manual_provider = screen.query_one("#settings-provider-manual-value", Input)
        provider.value = "__manual__"
        manual_provider.value = ""
        screen.handle_provider_value_changed(Select.Changed(provider, "__manual__"))
        screen.handle_provider_manual_value_changed(
            Input.Changed(manual_provider, ""),
        )
        await pilot.pause()
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        endpoint.value = "http://127.0.0.1:9099/v1"
        screen.handle_provider_endpoint_changed(Input.Changed(endpoint, endpoint.value))

        await pilot.click("#settings-save-category")
        text = _visible_text(screen)

        assert "Provider is required." in text

    assert mutations == []
    assert app.app_config["api_settings"] == {}


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_category_blocks_empty_manual_provider_save(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
        "streaming": True,
        "temperature": 0.7,
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider = screen.query_one("#settings-provider-value", Select)
        manual_provider = screen.query_one("#settings-provider-manual-value", Input)

        provider.value = "__manual__"
        manual_provider.value = ""
        screen.handle_provider_value_changed(Select.Changed(provider, "__manual__"))
        screen.handle_provider_manual_value_changed(
            Input.Changed(manual_provider, ""),
        )

        await pilot.click("#settings-save-category")
        text = _visible_text(screen)

        assert "Provider is required." in text

    assert mutations == []
    assert app.app_config["chat_defaults"]["provider"] == "OpenAI"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_blank_select_value_is_not_treated_as_provider(request):
    """task-565: ``Select.NULL`` is the real blank sentinel a blank Select
    delivers on this Textual version -- ``Select.BLANK`` doesn't exist, it
    silently resolves to the unrelated ``Widget.BLANK`` (``False``), so a
    test that simulates a blank selection must use ``Select.NULL`` too (see
    ``_select_value_text`` in settings_screen.py, the fix this exercises)."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider = screen.query_one("#settings-provider-value", Select)

        screen.handle_provider_value_changed(Select.Changed(provider, Select.NULL))

        draft = screen._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS]
        assert draft.values["provider"] is None
        assert "Select.NULL" not in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_revert_restores_provider_dependent_placeholders(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {
            "api_base_url": "https://api.openai.com/v1",
            "api_key_env_var": "OPENAI_API_KEY",
        },
        "llama_cpp": {},
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider = screen.query_one("#settings-provider-value", Select)
        endpoint = screen.query_one("#settings-provider-endpoint-value", Input)
        credential = screen.query_one("#settings-provider-credential-env-var", Input)

        assert endpoint.placeholder == "https://api.openai.com/v1"
        assert credential.placeholder == "OPENAI_API_KEY"

        provider.value = "llama_cpp"
        screen.handle_provider_value_changed(Select.Changed(provider, "llama_cpp"))
        assert endpoint.placeholder == "http://127.0.0.1:9099"
        assert credential.placeholder == "No credential required"

        await pilot.click("#settings-revert-category")
        await pilot.pause()
        # task-1340: revert of a dirty category asks for confirmation first.
        await pilot.click("#confirm-button")
        await pilot.pause()

        assert endpoint.placeholder == "https://api.openai.com/v1"
        assert credential.placeholder == "OPENAI_API_KEY"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_repopulation_is_not_a_user_edit(request, monkeypatch):
    """task-15740/15673: the app rewriting its own widgets must not stage edits.

    The bug class: `Input.Changed`/`Select.Changed` are POSTED messages, so
    they arrive after any `_syncing_*` flag has been dropped -- and a freshly
    MOUNTED Input posts Changed for its compose-time initial value too. Every
    programmatic repopulation therefore reached the staging handlers as if the
    user had typed it. Switching provider then marked `credential_env_var`,
    `endpoint` and `model_context_window` as edited-to-empty, and the empty
    context window aborted the whole save.

    This pins the distinction directly: the app path stays clean, a genuine
    user edit still stages.
    """
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        # The app's own repopulation path: switch provider, let every posted
        # echo drain.
        screen._apply_provider_value_change("llama_cpp")
        for _ in range(20):
            await pilot.pause(0.02)

        draft = screen._settings_drafts.get(SettingsCategoryId.PROVIDERS_MODELS)
        dirty = sorted(draft.dirty_keys) if draft is not None else []
        repopulation_dirt = {
            "credential_env_var",
            "endpoint",
            "model_context_window",
        } & set(dirty)
        assert not repopulation_dirt, (
            f"the provider switch's own widget rewrites were staged as user "
            f"edits: {sorted(repopulation_dirt)} (dirty={dirty})"
        )

        # A genuine user edit through the same widget still stages.
        screen.query_one("#settings-model-context-window", Input).value = "4096"
        for _ in range(10):
            await pilot.pause(0.02)

        draft = screen._settings_drafts.get(SettingsCategoryId.PROVIDERS_MODELS)
        assert draft is not None and "model_context_window" in draft.dirty_keys, (
            "a real edit to the context window must still register as dirty"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_user_emptied_context_window_still_refuses_the_save(
    request, monkeypatch
):
    """task-15740 AC#3: the guard is narrowed, not removed.

    Repopulation blanking the field must no longer abort the save -- but a user
    deliberately clearing it (with a model set) still must, with the existing
    message, and nothing persisted.
    """
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    saved = []
    monkeypatch.setattr(
        "tldw_chatbook.UI.Settings_Modules.settings_config_adapter.save_setting_to_cli_config",
        lambda section, key, value: saved.append((section, key, value)) or True,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        toasts = []
        host.notify = lambda message, **kwargs: toasts.append(
            (str(message), kwargs.get("severity"))
        )

        # A user edit that sets, then genuinely clears, the context window.
        context_input = screen.query_one("#settings-model-context-window", Input)
        context_input.value = "4096"
        await pilot.pause()
        context_input.value = ""
        for _ in range(10):
            await pilot.pause(0.02)

        screen.action_settings_save_category()
        await pilot.pause()

        assert (
            "Model context window must be a positive whole number.",
            "error",
        ) in toasts
        assert saved == []


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_settings_provider_switch_does_not_save_stale_endpoint(monkeypatch):
    # TASK-15512: real-app mount + guarded config loader under the per-test
    # sandbox trips the config-participant admission; keep the
    # collection-time profile (TASK-32873 per-node enrollment).
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "OpenAI",
        "model": "gpt-4.1",
        "streaming": True,
        "temperature": 0.7,
    }
    app.app_config["api_settings"] = {
        "openai": {"api_base_url": "https://api.openai.com/v1"},
        "llama_cpp": {},
    }
    mutations = _capture_provider_settings_mutations(monkeypatch)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.PROVIDERS_MODELS,
            selector="#settings-provider-endpoint-value",
        )
        await _wait_for_selector(
            screen,
            pilot,
            "#settings-provider-value OptionList",
        )
        provider = screen.query_one("#settings-provider-value", Select)
        provider.value = "llama_cpp"
        screen.handle_provider_value_changed(Select.Changed(provider, "llama_cpp"))

        assert screen.query_one("#settings-provider-endpoint-value", Input).value == ""
        credential = screen.query_one("#settings-provider-credential-env-var", Input)
        assert credential.value == ""
        assert credential.placeholder == "No credential required"
        await pilot.click("#settings-save-category")
        await pilot.click("#settings-save-category")

    assert len(mutations) == 1
    sections, deletes = mutations[0]
    assert "api_url" not in sections["api_settings.llama_cpp"]
    assert "api_url" in deletes["api_settings.llama_cpp"]
    assert sections["chat_defaults"] == {
        "provider": "llama_cpp",
        "model": "",
    }
    assert app.app_config["api_settings"]["llama_cpp"] == {
        "model": "",
        "credential_source": "none",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env_key", "persisted_source"),
    [
        (None, None),
        ("sk-llama-server-canary", None),
        (None, "environment"),
    ],
    ids=["legacy-env-unset", "legacy-env-set", "explicit-environment"],
)
@private_profile_test
async def test_settings_keyless_provider_save_keeps_template_env_name_out(
    request, monkeypatch, env_key, persisted_source
):
    """TASK-33001.7 AC#4: a keyless save writes no unused credential routing.

    The shipped template names ``LLAMA_CPP_API_KEY`` for llama.cpp ("if you
    set one on the server"), and Settings prefills that name, so saving the
    model used to write ``api_key_env_var`` plus ``credential_source =
    "environment"`` for a server that has no key. The real writer runs on
    this private profile's TLDW_CONFIG_PATH (no mocked config writer). With
    the variable unset the save records the explicit "none" decision and
    drops the name; with it set, a key IS configured and still resolves. An
    explicit persisted "environment" decision is the user's and is kept.
    Every case resolves the credential exactly as it did before the save.
    """
    import os

    from tldw_chatbook.Chat.provider_readiness import resolve_provider_credential

    if env_key is None:
        monkeypatch.delenv("LLAMA_CPP_API_KEY", raising=False)
    else:
        monkeypatch.setenv("LLAMA_CPP_API_KEY", env_key)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    config_path = await asyncio.to_thread(_private_config_path)
    template = tomllib.loads(
        await asyncio.to_thread(config_path.read_text, encoding="utf-8")
    )["api_settings"]["llama_cpp"]
    assert template["api_key_env_var"] == "LLAMA_CPP_API_KEY"
    assert not {"api_key", "credential_source"} & set(template)
    if persisted_source is not None:
        template["credential_source"] = persisted_source
    before = resolve_provider_credential("llama_cpp", template, environ=os.environ)

    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": ""}
    app.app_config["api_settings"] = {"llama_cpp": deepcopy(template)}
    host = DestinationHarness(app, "settings")
    toasts: list[str] = []
    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        host.notify = lambda message, **kwargs: toasts.append(str(message))
        model = screen.query_one("#settings-model-value", Input)
        model.value = "qwen3-coder"
        screen.handle_model_value_changed(Input.Changed(model, model.value))
        await pilot.click("#settings-save-category")
        await pilot.pause()
        # TASK-33002.3: the result line and the toast name the save's scope:
        # new chats and unused open chats; chats with work keep theirs.
        assert screen._provider_save_result == _PROVIDER_SAVED_WITH_SCOPE
        assert (
            _static_text(screen.query_one("#settings-provider-save-result", Static))
            == _PROVIDER_SAVED_WITH_SCOPE
        )
        assert toasts == [
            (
                "Provider and model settings saved: new chats and open chats "
                "nobody has used yet take them; chats with work keep their own "
                "settings (change them in Console with Alt+M)."
            )
        ]

    saved_bytes = await asyncio.to_thread(config_path.read_bytes)
    saved = tomllib.loads(saved_bytes.decode("utf-8"))["api_settings"]["llama_cpp"]
    assert saved["model"] == "qwen3-coder"
    after = resolve_provider_credential("llama_cpp", saved, environ=os.environ)
    assert after[:2] == before[:2]
    if persisted_source is not None:
        assert saved["credential_source"] == persisted_source
        assert saved["api_key_env_var"] == "LLAMA_CPP_API_KEY"
    elif env_key is None:
        assert "api_key_env_var" not in saved
        assert saved["credential_source"] == "none"
        assert after[0] is None
    else:
        assert after[0] == env_key

    # TASK-35835: the app's quit (persist_cli_config_for_shutdown) leaves the
    # file the save wrote byte for byte. It used to write the template merge
    # back, so the live run's config regained the template name 12s after
    # this save. The runtime still reads the template merged under the file,
    # so only the explicit decision keeps the name inert once it is exported.
    exported = env_key or "sk-exported-later"
    monkeypatch.setenv("LLAMA_CPP_API_KEY", exported)
    assert config_module.persist_cli_config_for_shutdown()
    assert await asyncio.to_thread(config_path.read_bytes) == saved_bytes
    expected = None if (env_key, persisted_source) == (None, None) else exported
    for config in (
        config_module.load_cli_config_and_ensure_existence(force_reload=True),
        tomllib.loads(await asyncio.to_thread(config_path.read_text, encoding="utf-8")),
    ):
        section = config["api_settings"]["llama_cpp"]
        assert (
            resolve_provider_credential("llama_cpp", section, environ=os.environ)[0]
            == expected
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_switch_updates_inspector_readiness(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4o"}
    app.app_config["api_settings"] = {
        "openai": {"api_base_url": "https://api.openai.com/v1"},
        "ollama": {"api_url": "http://localhost:11434/v1/chat/completions"},
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider = screen.query_one("#settings-provider-value", Select)

        provider.value = "ollama"
        screen.handle_provider_value_changed(Select.Changed(provider, "ollama"))
        await pilot.pause()

        assert screen.query_one("#settings-model-value", Input).value == ""
        # TASK-33005.7 (rewritten on purpose): the row ends with the word
        # the Key check row shows for the same connection.
        word = str(screen.query_one("#settings-provider-readiness", Static).renderable)
        assert (
            str(
                screen.query_one(
                    "#settings-provider-inspector-readiness", Static
                ).renderable
            )
            == f"Provider readiness: Ollama / not selected — {word}"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_switch_selects_provider_default_model(request):
    app = _build_test_app()
    app.providers_models = {"OpenAI": ["gpt-4o"], "Ollama": ["llama3"]}
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4o"}
    app.app_config["api_settings"] = {
        "openai": {"api_base_url": "https://api.openai.com/v1", "model": "gpt-4o"},
        "ollama": {
            "api_url": "http://localhost:11434/v1/chat/completions",
            "model": "llama3",
        },
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider = screen.query_one("#settings-provider-value", Select)

        provider.value = "ollama"
        screen.handle_provider_value_changed(Select.Changed(provider, "ollama"))
        await pilot.pause()

        assert screen.query_one("#settings-model-value", Input).value == "llama3"
        text = _visible_text(screen)
        assert "Provider readiness: Ollama / llama3" in text
        # TASK-33007.2, rewritten on purpose: the readiness block's source
        # lines are the Provider and Model rows' Source words now.
        for selector in ("#settings-provider-source", "#settings-model-source"):
            assert str(screen.query_one(selector, Static).renderable) == "edited *", (
                selector
            )
        assert "Provider readiness: Ollama / gpt-4o" not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_switch_resets_staged_model_for_each_provider_transition(
    request,
):
    app = _build_test_app()
    app.providers_models = {"OpenAI": ["gpt-4o"], "Ollama": ["llama3"]}
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4o"}
    app.app_config["api_settings"] = {
        "openai": {"api_base_url": "https://api.openai.com/v1", "model": "gpt-4o"},
        "ollama": {
            "api_url": "http://localhost:11434/v1/chat/completions",
            "model": "llama3",
        },
        "anthropic": {"api_base_url": "https://api.anthropic.com/v1"},
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider = screen.query_one("#settings-provider-value", Select)
        model_input = screen.query_one("#settings-model-value", Input)

        provider.value = "ollama"
        screen.handle_provider_value_changed(Select.Changed(provider, "ollama"))
        await pilot.pause()

        assert model_input.value == "llama3"

        provider.value = "openai"
        screen.handle_provider_value_changed(Select.Changed(provider, "openai"))
        await pilot.pause()

        assert model_input.value == "gpt-4o"
        # TASK-33005.7 (rewritten on purpose): the row ends with the word
        # the Key check row shows for the same connection.
        word = str(screen.query_one("#settings-provider-readiness", Static).renderable)
        assert (
            str(
                screen.query_one(
                    "#settings-provider-inspector-readiness", Static
                ).renderable
            )
            == f"Provider readiness: OpenAI / gpt-4o — {word}"
        )

        provider.value = "anthropic"
        screen.handle_provider_value_changed(Select.Changed(provider, "anthropic"))
        await pilot.pause()

        assert model_input.value == ""
        # TASK-33007.2, rewritten on purpose: settings-provider-readiness is
        # the Key check row's readiness word; the provider/model pair stays in
        # the Inspector row below.
        assert (
            str(screen.query_one("#settings-provider-readiness", Static).renderable)
            == "Not ready · no key"
        )
        # TASK-33005.7 (rewritten on purpose): the row ends with the word
        # the Key check row shows for the same connection.
        word = str(screen.query_one("#settings-provider-readiness", Static).renderable)
        assert (
            str(
                screen.query_one(
                    "#settings-provider-inspector-readiness", Static
                ).renderable
            )
            == f"Provider readiness: Anthropic / not selected — {word}"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_detail_shows_field_guidance_and_readable_draft_state(
    request,
):
    app = _build_test_app()
    app.providers_models = {"OpenAI": ["gpt-4o"], "Ollama": ["llama3"]}
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4o"}
    app.app_config["api_settings"] = {
        "openai": {"api_base_url": "https://api.openai.com/v1", "model": "gpt-4o"},
        "ollama": {
            "api_url": "http://localhost:11434/v1/chat/completions",
            "model": "llama3",
        },
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider = screen.query_one("#settings-provider-value", Select)

        provider.value = "ollama"
        screen.handle_provider_value_changed(Select.Changed(provider, "ollama"))
        await pilot.pause()

        text = _visible_text(screen)
        assert (
            str(screen.query_one("#settings-category-providers-models", Button).label)
            == "> Providers & Models *"
        )
        # TASK-33007.2, rewritten on purpose: the readiness block's source and
        # Endpoint lines are the rows' Source words and the Endpoint field.
        for selector in ("#settings-provider-source", "#settings-model-source"):
            assert str(screen.query_one(selector, Static).renderable) == "edited *", (
                selector
            )
        assert "settings_draft" not in text
        # Rewritten on purpose (review of #3057, R2 F5): the refreshed row is
        # folded at its dots, as it was composed, not left as one long token.
        endpoint_key = screen.query_one("#settings-provider-endpoint-key", Static)
        assert str(endpoint_key.renderable) == (
            "Endpoint key: api_settings.ollama.\n  api_url"
        )
        assert (
            screen.query_one("#settings-provider-endpoint-value", Input).value
            == "http://localhost:11434/v1/chat/completions"
        )
        # Review of PR #3057 (ruling C3), rewritten on purpose: a value read
        # from config reads "saved in config" on every row, as API key's does.
        assert (
            str(
                screen.query_one(
                    "#settings-provider-endpoint-source", Static
                ).renderable
            )
            == "saved in config"
        )
        assert (
            "Endpoint: api_settings.ollama.api_url=http://localhost:11434" not in text
        )
        # Capture finding 8 (TASK-33007), rewritten on purpose: one sentence
        # before discovery, not an instruction and an empty-state line.
        assert MODEL_DISCOVERY_IDLE_COPY in text

        screen.query_one("#settings-provider-endpoint-value", Input).focus()
        await pilot.pause()

        text = _visible_text(screen)
        assert "Focused setting: Endpoint" in text
        # TASK-33002.1: Endpoint help and range come from the field table.
        assert "Purpose: Server address the requests go to." in text
        # task-1716: the in-place refresh folds dotted keys at separators,
        # so the key spans two lines in visible text.
        assert "Saved as: api_settings.ollama." in text
        assert "api_url" in text
        # TASK-33007, rewritten on purpose: Ollama's Endpoint row reads
        # "required: the server's base URL", and the guide now says so too.
        assert (
            "Validation: an http:// or https:// address; "
            "required: the server's base URL" in text
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_custom_value_uses_manual_field_for_unknown_provider(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAi Typo", "model": "fake-model"}
    app.app_config["api_settings"] = {}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _select_settings_category(
            screen,
            pilot,
            SettingsCategoryId.PROVIDERS_MODELS,
            selector="#settings-provider-value",
        )

        assert (
            screen.query_one("#settings-provider-value", Select).value == "__manual__"
        )
        assert (
            screen.query_one("#settings-provider-manual-value", Input).value
            == "OpenAi Typo"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_manual_entry_promotes_known_provider_to_catalog_select(
    request,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAi Typo", "model": "fake-model"}
    app.app_config["api_settings"] = {}
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        provider = screen.query_one("#settings-provider-value", Select)
        manual_provider = screen.query_one("#settings-provider-manual-value", Input)

        manual_provider.value = "openai"
        screen.handle_provider_manual_value_changed(
            Input.Changed(manual_provider, "openai"),
        )

        assert provider.value == "openai"
        assert manual_provider.disabled is True
        assert manual_provider.value == ""


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_blocks_unknown_provider(request):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAi Typo", "model": "fake-model"}
    app.app_config["api_settings"] = {}
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        await _click_scrolled_settings_button(screen, pilot, "#settings-test-provider")
        await _wait_for_settings_text(screen, pilot, "Unknown provider")
        text = _visible_text(screen)

        assert "Unknown provider" in text
        label, verdict = _provider_test_rows_of(screen._provider_test_result)[1]
        assert label == "Config"  # [0] is the Readiness word (TASK-33005.3)
        assert "is not ready: Unknown provider" in verdict


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_uses_api_settings_env_var_without_secret_leak(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "Groq",
        "model": "llama-3.3-70b-versatile",
    }
    app.app_config["api_settings"] = {
        "groq": {
            "api_key_env_var": "GROQ_API_KEY",
        }
    }
    monkeypatch.setenv("GROQ_API_KEY", "gsk-secret-token")
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        await _click_scrolled_settings_button(screen, pilot, "#settings-test-provider")
        await _wait_for_settings_text(screen, pilot, "from env var GROQ_API_KEY")
        text = _visible_text(screen)

        # TASK-33007.2, rewritten on purpose: the API key row says where the
        # key comes from (the readiness block's "API key: env:..." is gone).
        assert "GROQ_API_KEY in your shell" in text
        assert (
            str(screen.query_one("#settings-provider-key-status", Static).renderable)
            == "from env var"
        )
        # TASK-33002.2 AC#3: the Key row names the source, never the value.
        assert dict(_provider_test_rows_of(screen._provider_test_result))["Key"] == (
            "from env var GROQ_API_KEY · present, not verified"
        )
        assert "gsk-secret-token" not in text


@pytest.mark.asyncio
@private_profile_test  # TASK-35011: rewritten, so it must run (not at setup)
async def test_settings_provider_model_discovery_controls_render_for_eligible_provider(
    request,
):
    app = _build_test_app()
    app.providers_models = {"openai": ["gpt-4.1"]}
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {
            "api_base_url": "https://api.openai.com/v1",
            "api_key_env_var": "OPENAI_API_KEY",
        },
    }
    app.llm_provider_catalog_scope_service = FakeSettingsModelDiscoveryScope(
        result=ModelDiscoveryResult(
            provider="openai",
            provider_list_key="openai",
            endpoint_fingerprint="fp-test",
            status="success",
            models=(_discovered_model("gpt-4o-mini"),),
        ),
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        discover = screen.query_one("#settings-discover-provider-models", Button)

        assert discover.disabled is False
        # Capture finding 8 (TASK-33007), rewritten on purpose: before any
        # discovery the list says one thing once ("Discover models from
        # configured endpoint" sat over "No discovered models yet. Use
        # Discover models after endpoint is configured.").
        assert screen._model_discovery_status == MODEL_DISCOVERY_IDLE_COPY
        assert MODEL_DISCOVERY_IDLE_COPY == (
            "No models discovered yet. Discover models lists what the "
            "configured endpoint serves."
        )
        assert _visible_text(screen).count("discovered yet") == 1
        assert "No discovered models yet" not in _visible_text(screen)
        # TASK-35011 (C-M2), rewritten on purpose: saving never resolves
        # capabilities, so the line no longer says it does.
        assert (
            "Capabilities unknown for models no catalog lists; text chat is assumed."
            in _visible_text(screen)
        )


@pytest.mark.asyncio
@private_profile_test  # TASK-35011: rewritten, so it must run (not at setup)
async def test_settings_provider_model_discovery_saves_selected_runtime_models(request):
    app = _build_test_app()
    app.providers_models = {"openai": ["gpt-4.1"]}
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {
            "api_base_url": "https://api.openai.com/v1",
            "api_key_env_var": "OPENAI_API_KEY",
        },
    }
    scope = FakeSettingsModelDiscoveryScope(
        result=ModelDiscoveryResult(
            provider="openai",
            provider_list_key="openai",
            endpoint_fingerprint="fp-test",
            status="success",
            models=(
                _discovered_model("gpt-4o-mini"),
                _discovered_model("gpt-4.1-nano"),
            ),
        ),
        persistence_result=PersistenceResult(
            provider="openai",
            provider_list_key="openai",
            status="saved",
            saved_model_ids=("gpt-4o-mini",),
            message="Saved 1 discovered model(s) to openai.",
        ),
    )
    app.llm_provider_catalog_scope_service = scope
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        await _click_scrolled_settings_button(
            screen, pilot, "#settings-discover-provider-models"
        )
        await _wait_for_settings_text(
            screen,
            pilot,
            # Capture finding 7 (TASK-33007), rewritten on purpose: the
            # provider's display name, not its config key, and no "(s)".
            # Capture round 2, finding 6: that report is the toast now; the
            # card shows the listing's count in the Saved model list title.
            "2 discovered, 2 not saved",
        )
        assert "Discovered 2 models from OpenAI." in [
            str(note.message) for note in pilot.app._notifications
        ]

        discovered_models = screen.query_one(
            "#settings-discovered-models-list",
            SelectionList,
        )
        discovered_models.select("gpt-4o-mini")

        await _click_scrolled_settings_button(
            screen, pilot, "#settings-save-discovered-provider-models"
        )
        await _wait_for_settings_text(
            screen,
            pilot,
            # Capture fix 3, finding 6, rewritten on purpose: the receipt names
            # the provider, not its config key; TASK-35011 (C4), again: and
            # the models it added.
            "Added gpt-4o-mini to OpenAI's model list.",
        )

    assert scope.discover_calls == [
        {
            "mode": "local",
            "provider": "openai",
            "staged_settings": {
                "api_settings": {
                    "openai": {
                        "api_base_url": "https://api.openai.com/v1",
                        "api_key_env_var": "OPENAI_API_KEY",
                    },
                },
            },
        },
    ]
    assert scope.persist_calls == [
        {
            "mode": "local",
            "provider": "openai",
            "model_ids": ["gpt-4o-mini"],
        },
    ]
    # TASK-35010, rewritten on purpose: after Save selected the saved lists
    # are the file's; this fake persist writes nothing to it.
    assert app.providers_models == config_module.get_cli_providers_and_models()


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_model_discovery_shows_ambiguous_provider_recovery(
    request,
):
    app = _build_test_app()
    app.providers_models = {"OpenAI": ["gpt-4.1"], "openai": ["gpt-4.1-mini"]}
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "OpenAI": {"api_base_url": "https://api.openai.com/v1"},
        "openai": {"api_base_url": "https://proxy.example.com/v1"},
    }
    app.llm_provider_catalog_scope_service = FakeSettingsModelDiscoveryScope(
        result=ModelDiscoveryResult(
            provider="openai",
            provider_list_key=None,
            endpoint_fingerprint=None,
            status="error",
            error=ModelDiscoveryError(
                kind="ambiguous_provider_key",
                message="Multiple provider setting blocks match this provider.",
                recovery_hint=(
                    "Keep only one normalized api_settings block for this provider before "
                    "discovering models."
                ),
            ),
        ),
    )
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        await _click_scrolled_settings_button(
            screen, pilot, "#settings-discover-provider-models"
        )
        await _wait_for_settings_text(
            screen,
            pilot,
            (
                "Multiple provider entries match this provider. Rename or remove "
                "duplicates before saving discovered models."
            ),
        )
        status_text = str(
            screen.query_one("#settings-model-discovery-status", Static).renderable
        )

    assert "https://api.openai.com/v1" not in status_text
    assert "https://proxy.example.com/v1" not in status_text


class ExplodingDiscoveryScope:
    """A scope service whose calls raise, for the unexpected-failure paths."""

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    async def discover_models(self, **kwargs):
        raise self._exc

    async def persist_discovered_models_to_settings(self, **kwargs):
        raise self._exc


@pytest.mark.asyncio
@private_profile_test
async def test_model_discovery_crash_status_is_plain_language_without_raw_exception(
    request,
):
    """TASK-23108: an unexpected discovery failure must not hand the raw
    exception repr to the user -- plain summary, next step, type name only."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.llm_provider_catalog_scope_service = ExplodingDiscoveryScope(
        RuntimeError("boom at https://api.example.com/v1 API_KEY=sk-super-secret")
    )
    screen = SettingsScreen(app)

    await screen._discover_provider_models()

    status = screen._model_discovery_status
    assert "boom" not in status
    assert "sk-super-secret" not in status
    assert status.startswith("Model discovery failed (RuntimeError).")
    assert "run Discover again" in status
    assert "Logs (F3)" in status


@pytest.mark.asyncio
@private_profile_test  # TASK-35011: rewritten, so it must run (not at setup)
async def test_discovered_model_save_crash_status_is_plain_language(request):
    """TASK-23108: same contract for the persistence path."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.llm_provider_catalog_scope_service = ExplodingDiscoveryScope(
        OSError("disk sadness /home/user/.config/tldw_cli/config.toml")
    )
    screen = SettingsScreen(app)
    screen._model_discovery_selected_model_ids = {"gpt-4o-mini"}

    await screen._save_selected_discovered_provider_models()

    status = screen._model_discovery_status
    assert "disk sadness" not in status
    assert status.startswith("Could not save the discovered models (OSError).")
    assert "Press Add to model list again" in status  # TASK-35011
    assert "Logs (F3)" in status


def test_failure_status_text_never_carries_raw_exception_text():
    """The helper's guarantee: only the type name crosses into the UI."""
    exc = ValueError("token=sk-live-1234 leaked into the message")
    text = failure_status_text("Something failed", exc, next_step="Try again.")
    assert text == (
        "Something failed (ValueError). Try again. Details are in Logs (F3)."
    )
    assert "sk-live-1234" not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_provider_test_does_not_depend_on_console_sampling_defaults(
    request,
    monkeypatch,
):
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "Ollama",
        "model": "llama3",
        "streaming": True,
        "temperature": "not-a-number",
    }

    # task-15270: Ollama is URL-based, so a passing readiness test now runs the
    # task-191 live endpoint probe -- which, once the harness stopped booting
    # with an empty config, meant a real socket to 127.0.0.1:11434 (the network
    # guard catches it). The probe is not this test's subject; stub the seam the
    # sibling probe tests already stub so the readiness line is what gets
    # asserted.
    async def fake_probe(base_url, **kwargs):
        return SettingsEndpointProbeOutcome(
            reachable=True,
            summary="reachable (3 models)",
            model_count=3,
        )

    monkeypatch.setattr(
        settings_endpoint_probe_module,
        "probe_settings_endpoint",
        fake_probe,
    )
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        screen.query_one(
            "#settings-model-profile-temperature", Input
        ).value = "not-a-number"

        await _click_scrolled_settings_button(screen, pilot, "#settings-test-provider")
        await _wait_for_settings_text(screen, pilot, "model listing reached")
        text = _visible_text(screen)

        rows = _provider_test_rows_of(screen._provider_test_result)
        assert rows[1] == ("Config", "Ollama is configured")  # [0]: Readiness
        assert "configuration=" not in text
        assert "is ready" not in text


def test_settings_provider_catalog_entries_do_not_import_chat_functions(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "tldw_chatbook.Chat.Chat_Functions":
            raise AssertionError(f"unexpected import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    screen = SettingsScreen(_app(defaults={"provider": "openai", "model": "gpt-4.1"}))

    entries = screen._provider_catalog_entries()

    assert entries
    assert {entry.readiness_key for entry in entries} >= {"openai", "llama_cpp"}


@pytest.mark.parametrize(
    ("button_id", "expected"),
    [
        ("#settings-category-appearance", "Global visual defaults"),
        ("#settings-category-storage", "Config path"),
        ("#settings-category-privacy-security", "Config encryption"),
        ("#settings-category-diagnostics", "Validate config"),
        ("#settings-category-advanced-config", "Raw TOML"),
    ],
)
@pytest.mark.asyncio
@private_profile_test
async def test_settings_first_slice_categories_have_real_content(
    request, button_id, expected
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        category_value = button_id.removeprefix("#settings-category-")
        await _select_settings_category(
            screen,
            pilot,
            category_value,
            expected_text=expected,
        )

        assert expected in _visible_text(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_privacy_and_diagnostics_label_unsupported_mutations_as_wip(
    request,
):
    # TASK-34100.4 review round 1 (F3): a private profile, because
    # `_build_test_app` reloads app config and trips ADR-126's
    # raw_source_selection_changed under the per-test redirect -- without it
    # this test never reached the Encryption card assertion.
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        for button_id, expected, exposes_raw_cli_draft in (
            (
                # TASK-34100.4: key encryption is now a password-gated card,
                # so Privacy & Security no longer labels it "not available".
                "#settings-category-privacy-security",
                "Encrypt keys…",
                True,
            ),
            (
                "#settings-category-diagnostics",
                "Diagnostics writes: not available yet",
                False,
            ),
        ):
            # Scroll the target into view before clicking: the category
            # rail is taller than the fixed pilot viewport, and Settings >
            # Workspaces (task 8) pushed Privacy & Security further down
            # the "Data & Privacy" group, so a raw pilot.click() can land
            # outside the visible screen region.
            await _open_settings_category(pilot, button_id)
            screen = _active_destination_screen(host)
            text = _visible_text(screen)

            assert expected in text
            if exposes_raw_cli_draft:
                # Privacy posture remains read-only; the raw CLI unlock is an
                # intentionally narrow editable draft (key encryption acts
                # through its own password-gated card, not the draft pair).
                assert screen.query_one("#settings-save-category", Button).disabled
                assert screen.query_one("#settings-revert-category", Button).disabled
            else:
                # task-1585: non-draft categories no longer render the pair.
                assert not screen.query("#settings-save-category")
                assert not screen.query("#settings-revert-category")


def _strip_sensitive_config_sections(app_config: dict) -> None:
    """Remove every already-configured secret leaf from ``app_config``.

    task-15270. Privacy-posture tests assert absolute counts, and the posture
    counts sensitive leaves across the entire config. Once the test harness
    began booting with the real (sandboxed) config rather than a three-key
    synthetic dict, those totals picked up unrelated secrets. This clears the
    slate so a test's own arrangement is the only thing counted.
    """
    from tldw_chatbook.UI.Screens.settings_privacy_security import (
        _is_configured_secret_value,
    )
    from tldw_chatbook.Utils.sensitive_config_keys import is_sensitive_config_key

    def _scrub(node: object) -> None:
        if isinstance(node, dict):
            for key, value in list(node.items()):
                if isinstance(value, (dict, list)):
                    _scrub(value)
                elif is_sensitive_config_key(key) and _is_configured_secret_value(
                    value
                ):
                    node[key] = ""
        elif isinstance(node, list):
            for value in node:
                _scrub(value)

    _scrub(app_config)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_privacy_security_renders_guided_redacted_posture(
    request, monkeypatch
):
    app = _build_test_app()
    # task-15270: the posture counts sensitive leaves across the WHOLE config
    # (`_sensitive_config_field_count` walks every leaf), so an absolute "2
    # present" only held while the harness booted with a near-empty dict. The
    # subject here is "given this posture input, render this text", so control
    # the whole input instead of layering two sections over the real config and
    # inheriting whatever secrets it carries.
    _strip_sensitive_config_sections(app.app_config)
    app.app_config.update(
        {
            "encryption": {"enabled": False},
            "api_settings": {
                "openai": {
                    "api_key_env_var": "OPENAI_API_KEY",
                    "api_key": DUMMY_REDACTION_CONFIG_VALUE,
                },
                "groq": {"api_key_env_var": "GROQ_API_KEY"},
            },
            "tldw_api": {"auth_token": DUMMY_REDACTION_SERVER_VALUE},
        }
    )
    monkeypatch.setenv("OPENAI_API_KEY", DUMMY_REDACTION_ENV_VALUE)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-privacy-security")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "Privacy posture" in text
        assert "Credential sources" in text
        assert "Data boundary" in text
        # TASK-34100.4: the Encryption card owns the state line.
        assert (
            "Config encryption: Off — API keys are stored as plain text in config.toml."
            in text
        )
        assert "Sensitive config fields: 2 present" in text
        assert "Provider env vars: 1 of 2 referenced env vars are set (1 unset)" in text
        assert "Provider config secrets: 1 present" in text
        assert "Preferred source: environment variables" in text
        assert "Credential mutation" not in text
        assert "Open Providers & Models" in text
        assert "Open Advanced Config" in text
        assert "Environment variables are preferred for provider credentials." in text
        assert DUMMY_REDACTION_ENV_VALUE not in text
        assert DUMMY_REDACTION_CONFIG_VALUE not in text
        assert DUMMY_REDACTION_SERVER_VALUE not in text
        # Privacy posture stays read-only; the action pair belongs solely to
        # the unchanged raw CLI unlock draft and starts disabled.
        assert screen.query_one("#settings-save-category", Button).disabled
        assert screen.query_one("#settings-revert-category", Button).disabled


@pytest.mark.asyncio
@private_profile_test
async def test_settings_privacy_security_recovery_actions_navigate_to_existing_categories(
    request,
):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-privacy-security")
        screen = _active_destination_screen(host)

        await _click_scrolled_settings_button(
            screen, pilot, "#settings-open-provider-credentials"
        )
        assert screen.active_category == SettingsCategoryId.PROVIDERS_MODELS.value

        await _open_settings_category(pilot, "#settings-category-privacy-security")
        await _click_scrolled_settings_button(
            screen, pilot, "#settings-open-advanced-config"
        )
        assert screen.active_category == SettingsCategoryId.ADVANCED_CONFIG.value


@pytest.mark.asyncio
@private_profile_test
async def test_settings_diagnostics_validate_and_reload_config_actions(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-diagnostics")
        screen = _active_destination_screen(host)
        await pilot.click("#settings-validate-config")
        await pilot.click("#settings-reload-config")
        text = _visible_text(screen)

        assert "Config validation: valid" in text
        assert "Config reload: loaded" in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_diagnostics_test_shortcut_runs_validate_and_reload(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-diagnostics")
        await pilot.press("t")
        screen = _active_destination_screen(host)
        await _wait_for_settings_text(screen, pilot, "Config reload: loaded")
        text = _visible_text(screen)

        assert "Config validation: valid" in text
        assert "Config reload: loaded" in text
        assert "No test action is available" not in text


@pytest.mark.asyncio
@private_profile_test
def test_settings_diagnostics_combined_helper_validates_once(
    request, monkeypatch, tmp_path
):
    class FakeAdapter:
        validate_calls = 0
        load_calls = 0

        def validate_config_file(self, path):
            FakeAdapter.validate_calls += 1
            return SettingsValidationResult(True, "valid once")

        def load(self, *, force_reload: bool = False):
            FakeAdapter.load_calls += 1
            return {"chat_defaults": {"provider": "OpenAI"}}

    app = _build_test_app()
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    config_path.write_text('[chat_defaults]\nprovider = "OpenAI"\n', encoding="utf-8")
    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)

    screen = SettingsScreen(app)
    validation_result, reload_result, loaded_config = (
        screen._diagnostics_validation_and_reload_results()
    )

    assert FakeAdapter.validate_calls == 1
    assert FakeAdapter.load_calls == 1
    assert "Config validation: valid - valid once" in validation_result
    assert f"Config source: {config_path}" in validation_result
    assert "Config reload: loaded" in reload_result
    assert f"Config source: {config_path}" in reload_result
    assert loaded_config == {"chat_defaults": {"provider": "OpenAI"}}


@pytest.mark.asyncio
@private_profile_test
def test_settings_diagnostics_combined_helper_skips_reload_when_invalid(
    request, monkeypatch, tmp_path
):
    class FakeAdapter:
        validate_calls = 0
        load_calls = 0

        def validate_config_file(self, path):
            FakeAdapter.validate_calls += 1
            return SettingsValidationResult(False, "broken TOML")

        def load(self, *, force_reload: bool = False):
            FakeAdapter.load_calls += 1
            return {"chat_defaults": {"provider": "OpenAI"}}

    app = _build_test_app()
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    config_path.write_text('[chat_defaults\nprovider = "OpenAI"\n', encoding="utf-8")
    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)

    screen = SettingsScreen(app)
    validation_result, reload_result, loaded_config = (
        screen._diagnostics_validation_and_reload_results()
    )

    assert FakeAdapter.validate_calls == 1
    assert FakeAdapter.load_calls == 0
    assert "Config validation: invalid - broken TOML" in validation_result
    assert f"Config source: {config_path}" in validation_result
    assert "Config reload: failed - broken TOML" in reload_result
    assert f"Config source: {config_path}" in reload_result
    assert loaded_config is None


@pytest.mark.asyncio
@private_profile_test
def test_settings_diagnostics_results_include_config_source_and_redact_errors(
    request,
    monkeypatch,
    tmp_path,
):
    class FakeAdapter:
        def validate_config_file(self, path):
            return SettingsValidationResult(
                False,
                f"OPENAI_API_KEY={DUMMY_REDACTION_CONFIG_VALUE} parse failure",
            )

        def load(self, *, force_reload: bool = False):
            raise AssertionError("invalid config must not reload")

    app = _build_test_app()
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    config_path.write_text("OPENAI_API_KEY='raw'\n[broken", encoding="utf-8")
    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)

    screen = SettingsScreen(app)
    validation_result, reload_result, loaded_config = (
        screen._diagnostics_validation_and_reload_results()
    )

    assert f"Config source: {config_path}" in validation_result
    assert f"Config source: {config_path}" in reload_result
    assert DUMMY_REDACTION_CONFIG_VALUE not in validation_result
    assert DUMMY_REDACTION_CONFIG_VALUE not in reload_result
    assert "OPENAI_API_KEY=<redacted>" in validation_result
    assert "OPENAI_API_KEY=<redacted>" in reload_result
    assert loaded_config is None


@pytest.mark.asyncio
@private_profile_test
def test_settings_diagnostics_invalid_config_source_does_not_duplicate_error(
    request,
    monkeypatch,
):
    screen = SettingsScreen(_build_test_app())

    def raise_invalid_config_path():
        raise ValueError(f"OPENAI_API_KEY={DUMMY_REDACTION_CONFIG_VALUE} path failure")

    monkeypatch.setattr(screen, "_config_path", raise_invalid_config_path)

    validation_result, reload_result, loaded_config = (
        screen._diagnostics_validation_and_reload_results()
    )

    assert validation_result.endswith("\nConfig source: invalid")
    assert reload_result.endswith("\nConfig source: invalid")
    assert "Config source: invalid - OPENAI_API_KEY=<redacted>" not in validation_result
    assert "Config source: invalid - OPENAI_API_KEY=<redacted>" not in reload_result
    assert DUMMY_REDACTION_CONFIG_VALUE not in validation_result
    assert DUMMY_REDACTION_CONFIG_VALUE not in reload_result
    assert loaded_config is None


@pytest.mark.asyncio
@private_profile_test
def test_settings_diagnostics_unexpected_config_path_errors_are_not_masked(
    request,
    monkeypatch,
):
    screen = SettingsScreen(_build_test_app())

    def raise_unexpected_config_path_error():
        raise AssertionError("programming regression")

    monkeypatch.setattr(screen, "_config_path", raise_unexpected_config_path_error)

    with pytest.raises(AssertionError, match="programming regression"):
        screen._diagnostics_validation_and_reload_results()


@pytest.mark.asyncio
@private_profile_test
def test_settings_diagnostics_strictly_reports_corrupt_toml(
    request, monkeypatch, tmp_path
):
    app = _build_test_app()
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    config_path.write_text('[chat_defaults\nprovider = "OpenAI"\n', encoding="utf-8")
    screen = SettingsScreen(app)

    assert "Config validation: invalid" in screen._validate_current_config()
    assert "Config reload: failed" in screen._reload_current_config()


#: A TLDW_CONFIG_PATH folder validate_path_simple refuses: a "~/" left inside
#: the path, refused before any filesystem access (TASK-47794). Shell
#: characters such as "$(" are not refused since TASK-38227, because they are
#: legal in a file name.
_REFUSED_CONFIG_DIR = "unsafe~"


def test_settings_storage_check_reports_path_readiness(monkeypatch, tmp_path):
    config_path = tmp_path / "config" / "config.toml"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    app = SimpleNamespace(
        app_config={},
        user_data_dir=data_dir,
        notifications_db_path=data_dir / "notifications.db",
        subscriptions_db_path=data_dir / "watchlists.db",
        workspaces_db_path=data_dir / "workspaces.db",
    )
    screen = SettingsScreen(app)

    result = screen._storage_check_results()

    assert result[0] == "Storage check: complete"
    assert "Config path parent: missing - parent writable" in result
    assert "User data directory: writable" in result
    assert "Notifications DB parent: writable" in result
    assert "Watchlists DB parent: writable" in result
    assert "Workspaces DB parent: writable" in result


def test_settings_storage_check_reports_invalid_config_path(monkeypatch):
    monkeypatch.setenv("TLDW_CONFIG_PATH", f"{_REFUSED_CONFIG_DIR}/config.toml")
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    result = screen._storage_check_results()

    assert result[0] == "Storage check: complete"
    assert any(row.startswith("Config path parent: invalid") for row in result)


def test_settings_storage_check_includes_configured_fallback_paths(
    monkeypatch, tmp_path
):
    config_path = tmp_path / "config.toml"
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    result = screen._storage_check_results()

    assert any(row.startswith("User data directory:") for row in result)
    assert any(row.startswith("Notifications DB parent:") for row in result)
    assert any(row.startswith("Watchlists DB parent:") for row in result)
    assert any(row.startswith("Workspaces DB parent:") for row in result)


def test_settings_storage_check_does_not_create_missing_config(monkeypatch, tmp_path):
    config_path = tmp_path / "missing" / "config.toml"
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    result = screen._storage_check_results()

    assert result[0] == "Storage check: complete"
    assert not config_path.exists()
    assert not config_path.parent.exists()


def test_settings_storage_check_reports_file_targets_as_invalid(monkeypatch, tmp_path):
    config_path = tmp_path / "config.toml"
    file_ancestor = tmp_path / "not-a-dir"
    file_ancestor.write_text("not a directory", encoding="utf-8")
    existing_file = tmp_path / "data-dir"
    existing_file.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    file_parent_result = screen._storage_path_status(
        "Workspaces DB parent",
        file_ancestor / "workspaces.db",
        directory=False,
    )
    directory_result = screen._storage_path_status(
        "User data directory",
        existing_file,
        directory=True,
    )

    assert file_parent_result == "Workspaces DB parent: invalid - expected directory"
    assert directory_result == "User data directory: invalid - expected directory"


def test_settings_storage_check_reports_empty_path_as_unconfigured(
    monkeypatch, tmp_path
):
    config_path = tmp_path / "config.toml"
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    assert screen._storage_path_status("User data directory", None, directory=True) == (
        "User data directory: not configured"
    )
    assert screen._storage_path_status("User data directory", "", directory=True) == (
        "User data directory: not configured"
    )


def test_settings_storage_check_reports_missing_path_with_parent_readiness(
    monkeypatch, tmp_path
):
    config_path = tmp_path / "config.toml"
    missing_dir = tmp_path / "missing-data-dir"
    missing_db = tmp_path / "missing-db" / "chatbook.db"
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    directory_status = screen._storage_path_status(
        "User data directory",
        missing_dir,
        directory=True,
    )
    file_status = screen._storage_path_status(
        "Notifications DB parent",
        missing_db,
        directory=False,
    )

    assert directory_status == "User data directory: missing - parent writable"
    assert file_status == "Notifications DB parent: missing - parent writable"


def test_settings_privacy_check_reports_redacted_secret_status(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", DUMMY_REDACTION_ENV_VALUE)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = SimpleNamespace(
        app_config={
            "encryption": {"enabled": False},
            "api_settings": {
                "openai": {
                    "api_key_env_var": "OPENAI_API_KEY",
                    "api_key": DUMMY_REDACTION_CONFIG_VALUE,
                },
                "groq": {"api_key_env_var": "GROQ_API_KEY"},
            },
            "chat_defaults": {"max_tokens": 4096},
            "tldw_api": {"auth_token": DUMMY_REDACTION_SERVER_VALUE},
        }
    )
    screen = SettingsScreen(app)

    result = screen._privacy_check_results()
    text = "\n".join(result)

    assert result[0] == "Privacy check: complete"
    assert "Config encryption: disabled" in result
    assert "Sensitive config fields: 2 present" in result
    assert "Provider env vars: 1 of 2 referenced env vars are set (1 unset)" in result
    assert "Redaction: active; raw secret values hidden" in result
    assert DUMMY_REDACTION_ENV_VALUE not in text
    assert DUMMY_REDACTION_CONFIG_VALUE not in text
    assert DUMMY_REDACTION_SERVER_VALUE not in text


def test_settings_privacy_check_reports_key_sources_and_data_boundaries(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", DUMMY_REDACTION_ENV_VALUE)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = SimpleNamespace(
        app_config={
            "encryption": {"enabled": True},
            "api_settings": {
                "openai": {
                    "api_key_env_var": "OPENAI_API_KEY",
                    "api_key": DUMMY_REDACTION_CONFIG_VALUE,
                },
                "groq": {"api_key_env_var": "GROQ_API_KEY"},
            },
            "tldw_api": {"auth_token": DUMMY_REDACTION_SERVER_VALUE},
        }
    )
    screen = SettingsScreen(app)

    result = screen._privacy_check_results()
    text = "\n".join(result)

    assert "Sensitive config fields: 2 present" in result
    assert (
        "Provider key source: environment 1 present / 1 missing; "
        "provider config secrets 1 present"
    ) in result
    assert (
        "Data boundary: local data stays local unless explicit server handoff or sync is enabled"
        in result
    )
    assert (
        "Server boundary: server tokens are reported as configured/missing only"
        in result
    )
    assert DUMMY_REDACTION_ENV_VALUE not in text
    assert DUMMY_REDACTION_CONFIG_VALUE not in text
    assert DUMMY_REDACTION_SERVER_VALUE not in text


def test_settings_privacy_secret_count_ignores_non_secret_numeric_token_limits():
    app = SimpleNamespace(
        app_config={
            "api_settings": {
                "openai": {
                    "api_key": DUMMY_REDACTION_CONFIG_VALUE,
                    "max_tokens": 4096,
                },
            },
            "chat_defaults": {
                "max_tokens": 2048,
                "token_budget": 512,
            },
        }
    )
    screen = SettingsScreen(app)

    result = screen._privacy_check_results()

    assert "Sensitive config fields: 1 present" in result


@pytest.mark.asyncio
@private_profile_test
async def test_settings_storage_test_shortcut_runs_safety_check(
    request, monkeypatch, tmp_path
):
    from tldw_chatbook import config

    config_path = Path(config.get_cli_config_path())
    # The private-profile child selects this path before imports.
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    app = _build_test_app()
    app.user_data_dir = data_dir
    app.notifications_db_path = data_dir / "notifications.db"
    app.subscriptions_db_path = data_dir / "watchlists.db"
    app.workspaces_db_path = data_dir / "workspaces.db"
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-storage")
        screen = _active_destination_screen(host)

        assert screen.query_one("#settings-check-storage")
        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert screen.query_one("#settings-revert-category", Button).disabled is True

        await pilot.press("t")
        await _wait_for_settings_text(screen, pilot, "Storage check: complete")
        text = _visible_text(screen)

        assert "Storage defaults are valid. Changes apply on next app launch." in text
        assert "Base data directory:" in text
        assert "Workspaces DB:" in text
        assert "No test action is available" not in text
        assert screen.query_one("#settings-save-category", Button).disabled is True
        assert screen.query_one("#settings-revert-category", Button).disabled is True


@pytest.mark.asyncio
@private_profile_test
async def test_settings_privacy_security_test_shortcut_runs_privacy_check(
    request, monkeypatch
):
    app = _build_test_app()
    # task-15270: see `_strip_sensitive_config_sections` -- the asserted count
    # is over the whole config, not just the section arranged below.
    _strip_sensitive_config_sections(app.app_config)
    app.app_config["api_settings"] = {
        "openai": {
            "api_key_env_var": "OPENAI_API_KEY",
            "api_key": DUMMY_REDACTION_CONFIG_VALUE,
        }
    }
    monkeypatch.setenv("OPENAI_API_KEY", DUMMY_REDACTION_ENV_VALUE)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-privacy-security")
        screen = _active_destination_screen(host)

        assert screen.query_one("#settings-check-privacy")
        assert screen.query_one("#settings-save-category", Button).disabled
        assert screen.query_one("#settings-revert-category", Button).disabled

        await pilot.press("t")
        await _wait_for_settings_text(screen, pilot, "Privacy check: complete")
        text = _visible_text(screen)

        assert "Provider env vars: 1 of 1 referenced env vars are set (0 unset)" in text
        assert "Sensitive config fields: 1 present" in text
        assert DUMMY_REDACTION_ENV_VALUE not in text
        assert DUMMY_REDACTION_CONFIG_VALUE not in text
        assert "No test action is available" not in text
        assert screen.query_one("#settings-save-category", Button).disabled
        assert screen.query_one("#settings-revert-category", Button).disabled


@pytest.mark.asyncio
@private_profile_test
async def test_settings_privacy_shortcut_passes_stable_config_snapshot_to_worker(
    request,
):
    app = _build_test_app()
    app.app_config["api_settings"] = {
        "openai": {
            "api_key_env_var": "OPENAI_API_KEY",
            "api_key": DUMMY_REDACTION_CONFIG_VALUE,
        }
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-privacy-security")
        screen = _active_destination_screen(host)
        captured = {}

        def fake_privacy_worker(app_config_snapshot):
            captured["snapshot"] = app_config_snapshot

        screen._privacy_check_worker = fake_privacy_worker
        screen.action_settings_test_category()

        snapshot = captured["snapshot"]
        assert snapshot == app.app_config
        assert snapshot is not app.app_config
        assert snapshot["api_settings"] is not app.app_config["api_settings"]
        app.app_config["api_settings"]["openai"]["api_key"] = "changed-after-dispatch"
        assert (
            snapshot["api_settings"]["openai"]["api_key"]
            == DUMMY_REDACTION_CONFIG_VALUE
        )


@pytest.mark.asyncio
@private_profile_test
def test_settings_config_path_validates_env_override(request, monkeypatch):
    app = _build_test_app()
    screen = SettingsScreen(app)
    monkeypatch.setenv("TLDW_CONFIG_PATH", f"{_REFUSED_CONFIG_DIR}/config.toml")

    with pytest.raises(ValueError):
        screen._config_path()


@pytest.mark.asyncio
@private_profile_test
def test_settings_config_path_delegates_to_shared_accessor(
    request, monkeypatch, tmp_path
):
    """Regression test for task-851 review finding 5.

    ``SettingsScreen._config_path()`` used to re-spell
    ``config._get_effective_config_path()``'s override/validate logic
    verbatim instead of calling it -- the exact re-spelled-accessor drift
    shape this whole audit is about. Monkeypatching the shared accessor
    (``config.get_cli_config_path``, the public wrapper every other
    effective-path call site in this app uses) must change what
    ``_config_path()`` returns; a re-implementation would not react to
    that patch (it would keep resolving the override itself instead).
    """
    app = _build_test_app()
    screen = SettingsScreen(app)

    sentinel = tmp_path / "sentinel-config.toml"
    monkeypatch.setattr(settings_screen_module, "get_cli_config_path", lambda: sentinel)

    assert screen._config_path() == sentinel


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_config_path_label_hides_local_directory(
    request, monkeypatch, tmp_path
):
    config_path = tmp_path / "config" / "config.toml"
    monkeypatch.setattr(
        settings_screen_module, "get_cli_config_path", lambda: config_path
    )
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    value = screen._config_path_overview_value()

    assert "config.toml — override config, writable" in value
    assert str(config_path) not in value
    assert str(tmp_path) not in value


@pytest.mark.asyncio
@private_profile_test
async def test_settings_advanced_config_save_reports_invalid_env_override(
    request, monkeypatch, tmp_path
):
    # Outside a private profile no config file can be read, so this test
    # passed for any override. Inside one, a valid override loads and saves
    # ("Saved; backup created."), so only the refusal blocks it (TASK-47794).
    from tldw_chatbook.UI.Settings_Modules.settings_advanced_config import (
        AdvancedConfigSettings,
    )

    monkeypatch.setenv(
        "TLDW_CONFIG_PATH", str(tmp_path / _REFUSED_CONFIG_DIR / "config.toml")
    )
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    await model.inspect_current()
    model.edit('[chat_defaults]\nprovider = "Ollama"\n')
    await model.validate()
    await model.save()
    assert not model.can_save
    assert model.state.snapshot is None
    # The exact copy, so no path can leak into it.
    assert model.status == "Save blocked. Revert to reload the config file first."


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_settings_advanced_config_shows_raw_editor_and_safety_actions():
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)

        assert "Raw TOML bypasses guided validation" in text
        assert screen.query_one("#settings-advanced-config-editor", TextArea)
        assert screen.query_one("#settings-advanced-validate-config")
        save_button = screen.query_one("#settings-advanced-save-config")
        assert save_button.disabled
        assert "Not validated." in text
        assert "Save blocked until the current text validates" in text


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_settings_advanced_config_keeps_safety_actions_before_raw_editor():
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-advanced-config-actions")
        await _wait_for_selector(screen, pilot, "#settings-advanced-config-editor")
        actions = screen.query_one("#settings-advanced-config-actions")
        editor = screen.query_one("#settings-advanced-config-editor", TextArea)

        assert actions.region.height > 0
        assert actions.region.width > 0
        assert actions.region.y < editor.region.y


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_settings_advanced_config_uses_editor_owned_scroll_region():
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-advanced-config-editor")
        detail_pane = screen.query_one("#settings-detail-pane")
        editor = screen.query_one("#settings-advanced-config-editor", TextArea)

        assert not isinstance(detail_pane, VerticalScroll)
        assert editor.region.height > 0


def test_settings_pane_widths_are_owned_by_stylesheet_not_inline_python():
    source = inspect.getsource(SettingsScreen.compose_content)
    css = Path("tldw_chatbook/css/features/_settings.tcss").read_text(encoding="utf-8")
    tokens = Path("tldw_chatbook/css/core/_variables.tcss").read_text(encoding="utf-8")

    assert ".styles.width" not in source
    for selector, expected_width in (
        ("#settings-category-pane", "$ds-size-30"),
        ("#settings-detail-pane", "$ds-fr-6"),
        ("#settings-impact-pane", "$ds-fr-2"),
    ):
        marker = f"{selector} {{"
        block_start = css.index(marker)
        block_end = css.index("}", block_start)
        block = css[block_start:block_end]

        assert f"width: {expected_width};" in block

    card_start = css.index("#settings-advanced-config-card {")
    card_end = css.index("}", card_start)
    card_block = css[card_start:card_end]
    assert "height: $ds-height-fill;" in card_block
    assert "min-height: $ds-size-0;" in card_block
    for token, value in (
        ("$ds-size-30", "30"),
        ("$ds-fr-6", "6fr"),
        ("$ds-fr-2", "2fr"),
        ("$ds-height-fill", "1fr"),
        ("$ds-size-0", "0"),
    ):
        assert f"{token}: {value};" in tokens


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_settings_advanced_config_blocks_invalid_toml_and_redacts_secret():
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)
        editor = screen.query_one("#settings-advanced-config-editor", TextArea)
        editor.text = "OPENAI_API_KEY=sk-secret-token\n[broken"

        await pilot.click("#settings-advanced-validate-config")
        await _wait_for_settings_text(screen, pilot, "Invalid TOML.")
        text = _visible_text(screen)

        assert "Invalid TOML." in text
        assert "sk-secret-token" not in text


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_settings_advanced_config_blocks_non_mapping_toml_on_save():
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)
        editor = screen.query_one("#settings-advanced-config-editor", TextArea)
        editor.text = "42"

        save_button = screen.query_one("#settings-advanced-save-config")

        assert save_button.disabled
        await pilot.pause()
        await screen._raw_config_model().validate()
        assert "Invalid TOML" in screen._raw_config_model().result
        assert not screen._raw_config_model().can_save


@private_profile_test
@pytest.mark.asyncio
async def test_settings_advanced_config_saves_atomically_with_backup(
    request, monkeypatch, tmp_path
):
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    await asyncio.to_thread(
        config_path.write_text,
        '[chat_defaults]\nprovider = "OpenAI"\n',
        encoding="utf-8",
    )
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)
        editor = screen.query_one("#settings-advanced-config-editor", TextArea)
        editor.text = '[chat_defaults]\nprovider = "Ollama"\nmodel = "llama3"\n'

        assert screen.query_one("#settings-advanced-save-config").disabled

        await pilot.click("#settings-advanced-validate-config")
        await _wait_for_settings_text(screen, pilot, "Valid TOML.")
        assert not screen.query_one("#settings-advanced-save-config").disabled
        await pilot.click("#settings-advanced-save-config")
        await _wait_for_settings_text(screen, pilot, "Saved;")
        text = _visible_text(screen)

        assert "Saved;" in text
        assert "Current text validated." in text

    assert await asyncio.to_thread(config_path.read_text, encoding="utf-8") == (
        '[chat_defaults]\nprovider = "Ollama"\nmodel = "llama3"\n'
    )
    assert await asyncio.to_thread(config_path.with_suffix(".toml.bak").exists)
    assert app.app_config["chat_defaults"]["provider"] == "Ollama"
    assert app.app_config["chat_defaults"]["model"] == "llama3"


@private_profile_test
@pytest.mark.asyncio
async def test_settings_advanced_config_loads_backup_preview_without_saving(
    request, monkeypatch, tmp_path
):
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    backup_path = config_path.with_suffix(".toml.bak")
    current_text = '[chat_defaults]\nprovider = "OpenAI"\n'
    backup_text = '[chat_defaults]\nprovider = "Ollama"\nmodel = "llama3"\n'
    await asyncio.to_thread(config_path.write_text, current_text, encoding="utf-8")
    await asyncio.to_thread(backup_path.write_text, backup_text, encoding="utf-8")
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)
        editor = screen.query_one("#settings-advanced-config-editor", TextArea)

        assert editor.text == current_text

        await pilot.click("#settings-advanced-load-backup")
        await _wait_for_settings_text(screen, pilot, "Backup loaded as a draft")
        text = _visible_text(screen)

        assert editor.text == backup_text
        assert (
            await asyncio.to_thread(config_path.read_text, encoding="utf-8")
            == current_text
        )
        assert screen.query_one("#settings-advanced-save-config").disabled
        assert "Validate before saving" in text


@pytest.mark.asyncio
async def test_settings_advanced_config_backup_preview_handles_config_path_errors(
    monkeypatch,
):
    from tldw_chatbook.UI.Settings_Modules.settings_advanced_config import (
        AdvancedConfigSettings,
    )

    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    await model.inspect_current()
    original = model.state.text

    def raise_config_path_error():
        raise RuntimeError(
            f"OPENAI_API_KEY={DUMMY_REDACTION_CONFIG_VALUE} path failure"
        )

    monkeypatch.setattr(
        model.adapter, "read_backup_serialized", raise_config_path_error
    )
    await model.replace_draft("backup", model.state.revision)
    assert "Could not load" in model.status
    assert DUMMY_REDACTION_CONFIG_VALUE not in model.status
    assert model.state.text == original


@private_profile_test
@pytest.mark.asyncio
async def test_settings_advanced_config_load_backup_reports_decode_failure(
    request,
    monkeypatch,
    tmp_path,
):
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    backup_path = config_path.with_suffix(".toml.bak")
    current_text = '[chat_defaults]\nprovider = "OpenAI"\n'
    await asyncio.to_thread(config_path.write_text, current_text, encoding="utf-8")
    await asyncio.to_thread(backup_path.write_bytes, b"\xff\xfe\xfa")
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)
        editor = screen.query_one("#settings-advanced-config-editor", TextArea)

        await pilot.click("#settings-advanced-load-backup")
        await _wait_for_settings_text(screen, pilot, "Could not load config text")

        assert editor.text == current_text
        assert "encoding" in screen._raw_config_model().result
        assert screen.query_one("#settings-advanced-save-config").disabled


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_settings_advanced_config_guided_path_buttons_escape_raw_toml():
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        screen = _active_destination_screen(host)

        assert screen.query_one("#settings-advanced-open-providers-models", Button)
        assert screen.query_one("#settings-advanced-open-console-behavior", Button)
        assert screen.query_one("#settings-advanced-open-diagnostics", Button)
        screen.query_one("#settings-advanced-guide", Collapsible).collapsed = False
        await pilot.pause()

        await pilot.click("#settings-advanced-open-providers-models")
        await _wait_for_settings_text(screen, pilot, "Provider catalog")

        assert screen.active_category == SettingsCategoryId.PROVIDERS_MODELS.value
        assert "Selected category: Providers & Models" in _visible_text(screen)


@private_profile_test
@pytest.mark.asyncio
async def test_settings_advanced_config_new_file_save_reports_no_backup(
    request, monkeypatch, tmp_path
):
    from tldw_chatbook.UI.Settings_Modules.settings_advanced_config import (
        AdvancedConfigSettings,
    )

    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    await asyncio.to_thread(config_path.unlink, missing_ok=True)
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    await model.inspect_current()
    model.edit('[chat_defaults]\nprovider = "Ollama"\n')
    await model.validate()
    await model.save()
    assert "Saved; no previous file" in model.result
    assert await asyncio.to_thread(config_path.exists)
    assert not await asyncio.to_thread(config_path.with_suffix(".toml.bak").exists)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_settings_mount_triggers_at_most_one_post_mount_recompose():
    """task-290: on_mount used to fire TWO independent thread workers whose
    completions each set a recompose=True reactive at its own moment -- two
    full-screen recomposes shortly after mount (the "mount storm"). The
    combined _refresh_sync_rows worker applies both row sets in one
    message-loop slot, so compose runs at most twice total: the initial
    mount compose plus ONE coalesced storm recompose."""
    compose_calls = 0
    original_compose = SettingsScreen.compose

    def counting_compose(self):
        nonlocal compose_calls
        compose_calls += 1
        yield from original_compose(self)

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    with patch.object(SettingsScreen, "compose", counting_compose):
        async with host.run_test(size=(180, 50)) as pilot:
            await _settle_settings_mount_storm(pilot)
            # Extra settles: give any straggler recompose a chance to fire
            # so the assertion below is a real ceiling, not a lucky read.
            await pilot.pause()
            await pilot.pause()

    assert compose_calls <= 2, (
        f"Settings composed {compose_calls} times after mount -- the sync-rows "
        "refresh storm is no longer coalesced (task-290)."
    )


def test_settings_source_labels_cover_every_resolvable_source():
    """Pin the source-label map to exactly the source keys Settings shows.

    TASK-1310 review follow-up: the Providers category must never render a
    raw `key.replace("_", " ")` fallback (the stale
    `console_control`/`app_reactive` keys did exactly that for
    `console_session` after task-648's rename).

    TASK-33007.2, rewritten on purpose: the readiness block's source labels
    became the Provider and Model rows' Source words.

    Review of PR #3057 (R1 #18), rewritten on purpose: Settings resolves
    with no Console arguments, so "this chat" and "built-in" were words
    nothing could show ("default" is a key the resolver never returns); an
    unknown key reads as the saved default.

    Fix round 1 (finding 5), rewritten on purpose: the rows take their
    source from `_provider_selection_source`, whose third answer is a linked
    form nobody has edited ("navigation").
    """
    from tldw_chatbook.UI.Settings_Modules.providers_models_card import (
        SELECTION_SOURCE_WORDS,
        selection_source_word,
    )

    assert set(SELECTION_SOURCE_WORDS) == {
        "settings_draft",
        "chat_defaults",
        "navigation",
    }
    assert selection_source_word("console_session", "openai") == "new-chat default"


# ---- [chat.images] render_remote_images toggle (task-1537 settings UI) ----


@pytest.mark.asyncio
@private_profile_test
def test_remote_images_toggle_value_reflects_config(request):
    """The remote-images Checkbox's value mirrors [chat.images].render_remote_images.

    Rewritten on purpose (#3057 capture finding 12): the toggle was a Button
    labelled "Enabled"/"Disabled"; it is a Checkbox built from this value.
    """
    app = _build_test_app()
    app.app_config["COMPREHENSIVE_CONFIG_RAW"] = {
        "chat": {"images": {"render_remote_images": True}}
    }
    screen = SettingsScreen(app)

    assert screen._remote_images_enabled() is True

    app.app_config["COMPREHENSIVE_CONFIG_RAW"]["chat"]["images"][
        "render_remote_images"
    ] = False
    assert screen._remote_images_enabled() is False


@pytest.mark.asyncio
@private_profile_test
def test_remote_images_toggle_persists_and_pokes_live_config(request, monkeypatch):
    """Toggling persists the dotted section AND updates the live app_config.

    The App captures ``app_config`` once at startup, so the persisted write
    alone would not take effect until restart -- the toggle must also poke
    the in-memory raw tree the transcript gate reads.
    """
    app = _build_test_app()
    app.app_config["COMPREHENSIVE_CONFIG_RAW"] = {"chat": {"images": {}}}
    screen = SettingsScreen(app)
    # Persistence is queued through an app-owned worker, while this screen
    # is never mounted. Patch the enqueue seam to retain this test's original
    # dotted-section payload and live-config assertions.
    saved = []
    screen._persist_remote_images_toggle = lambda next_value: saved.append(
        {"chat.images": {"render_remote_images": next_value}}
    )

    enabled = screen._toggle_remote_images()

    assert enabled is True
    assert saved == [{"chat.images": {"render_remote_images": True}}]
    assert (
        app.app_config["COMPREHENSIVE_CONFIG_RAW"]["chat"]["images"][
            "render_remote_images"
        ]
        is True
    )


# ---- task-1564: footer bindings match reality ----


@pytest.mark.asyncio
@private_profile_test
def test_footer_entries_drop_test_hint_where_no_test_action_exists(request):
    """Categories without a test action must not advertise "t test category"
    (the static footer used to over-promise; Image Gen answers the key with
    a "No test action" toast)."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    screen.active_category = SettingsCategoryId.ARTIFACTS.value

    entries = screen._footer_shortcut_entries()

    keys = [key for key, _ in entries]
    assert "t" not in keys


@pytest.mark.asyncio
@private_profile_test
def test_footer_entries_advertise_test_where_it_acts(request):
    """Categories with a real test action keep the t hint."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    screen.active_category = SettingsCategoryId.PROVIDERS_MODELS.value

    entries = screen._footer_shortcut_entries()

    assert ("t", "test provider") in entries


@pytest.mark.asyncio
@private_profile_test
def test_filter_matches_owned_config_keys(request):
    """The "/" filter indexes each category's owned TOML keys: searching a
    setting name surfaces the category that owns it (task-1564 -- the
    Owns: data existed but was unsearchable, forcing a 23-category scan)."""
    app = _build_test_app()
    screen = SettingsScreen(app)

    matches = screen._filtered_category_summaries("paste_collapse_threshold")

    assert any(
        summary.category is SettingsCategoryId.CONSOLE_BEHAVIOR for summary in matches
    )


# ---- rescore P1 batch: Theme recompose storm + footer save/revert honesty ----


@pytest.mark.asyncio
@private_profile_test
async def test_theme_category_settles_without_recompose_storm(request):
    """Opening Theme must converge: the mounted editor instance survives.

    Regression (rescore P1): each freshly-mounted editor posted
    ThemeModifiedStatus(False) at init then (True) after its programmatic
    load, so theme_editor_modified (recompose=True) flipped forever; every
    flip replaced the editor and the whole screen -- a busy loop that
    starved the event loop and froze the app for keyboard AND mouse input.
    """
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-theme")
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-theme-editor", timeout=8.0)
        for _ in range(6):
            await pilot.pause()
        first = screen.query_one("#settings-theme-editor")
        for _ in range(12):
            await pilot.pause()
        second = screen.query_one("#settings-theme-editor")
        assert first is second, "Theme editor was replaced: recompose storm"
        assert screen.theme_editor_modified is False


@pytest.mark.asyncio
@private_profile_test
def test_footer_entries_drop_save_revert_where_no_draft_model_exists(request):
    """Categories outside the guided draft model must not advertise
    "s save category | r revert category": both keys answer with an
    informational toast there (read-only Artifacts, autosave Splash,
    immediate-apply Workspaces, editor-owned Theme). Mirrors the task-1564
    gating that already keeps the ``t`` hint honest."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    for category in (
        SettingsCategoryId.ARTIFACTS,
        SettingsCategoryId.SPLASH_SCREEN,
        SettingsCategoryId.WORKSPACES,
        SettingsCategoryId.THEME,
    ):
        screen.active_category = category.value
        keys = [key for key, _ in screen._footer_shortcut_entries()]
        assert "s" not in keys, category
        assert "r" not in keys, category


@pytest.mark.asyncio
@private_profile_test
def test_footer_entries_advertise_save_revert_where_draft_model_acts(request):
    """Every guided-mutation category keeps the s/r hints."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    for category in settings_screen_module.GUIDED_SETTINGS_MUTATION_CATEGORIES:
        screen.active_category = category.value
        entries = screen._footer_shortcut_entries()
        assert ("s", "save category") in entries, category
        assert ("r", "revert category") in entries, category


@pytest.mark.asyncio
@private_profile_test
def test_footer_entries_privacy_keeps_test_and_raw_cli_save_revert(request):
    """Privacy exposes test plus bounded raw-CLI draft actions."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    screen.active_category = SettingsCategoryId.PRIVACY_SECURITY.value

    entries = screen._footer_shortcut_entries()

    assert ("t", "check privacy") in entries
    assert ("s", "save category") in entries
    assert ("r", "revert category") in entries


@pytest.mark.asyncio
@private_profile_test
async def test_theme_user_edit_does_not_remount_editor(request):
    """A real color edit must keep the SAME editor instance mounted.

    Qodo review of PR #1125: with theme_editor_modified as a recompose=True
    reactive, the FIRST user edit posted ThemeModifiedStatus(True), the
    screen recomposed, and the freshly-mounted editor discarded the
    in-progress input -- then, storm-fix in place, the dirty flag stuck at
    True with a clean editor. The dirty state must surface through targeted
    refreshes instead (the InternalPromptsPanel.Modified idiom).
    """
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-theme")
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-theme-editor", timeout=8.0)
        for _ in range(6):
            await pilot.pause()
        editor = await open_theme_editor(host, pilot)
        # Clone opens clean (TASK-32948 PR 2); kept so the edit is the only signal.
        editor.is_modified = False
        for _ in range(6):
            await pilot.pause()
        assert screen.theme_editor_modified is False
        target = editor.query_one("#settings-theme-color-primary", Input)
        target.value = "#123456"
        for _ in range(6):
            await pilot.pause()
        assert screen.query_one("#settings-theme-editor") is editor, (
            "user edit recomposed the screen and replaced the editor"
        )
        assert target.value == "#123456"
        assert screen.theme_editor_modified is True
        note = screen.query_one("#settings-theme-unsaved-note", Static)
        assert "Yes" in str(note.renderable)


# ---- task-1584: filter correctness (ranking, refocus, placeholder) ----


@pytest.mark.asyncio
@private_profile_test
def test_filter_word_boundary_match_outranks_substring(request):
    """'rag' must surface Library/RAG first, not Storage (live-confirmed:
    the bare substring 'sto-RAG-e' tied on rank tier and won on list index).
    Word-boundary matches in the primary haystack outrank mid-word ones."""
    app = _build_test_app()
    screen = SettingsScreen(app)

    matches = screen._filtered_category_summaries("rag")

    assert matches, "no matches for 'rag'"
    assert matches[0].category is SettingsCategoryId.LIBRARY_RAG
    assert any(s.category is SettingsCategoryId.STORAGE for s in matches), (
        "substring matches must still be findable, just ranked later"
    )


@pytest.mark.asyncio
@private_profile_test
def test_filter_rank_tiers_keep_relative_order(request):
    """Primary (id/title) matches still beat description matches, which beat
    owned-config-key matches, regardless of the word-boundary sub-ranking."""
    app = _build_test_app()
    screen = SettingsScreen(app)

    primary = screen._category_search_rank(
        screen._category_summary_by_id(SettingsCategoryId.THEME), "theme"
    )
    owned = screen._category_search_rank(
        screen._category_summary_by_id(SettingsCategoryId.CONSOLE_BEHAVIOR),
        "paste_collapse_threshold",
    )
    assert primary is not None and owned is not None
    assert primary < owned


@pytest.mark.asyncio
@private_profile_test
async def test_slash_refocus_selects_existing_filter_text(request):
    """Pressing '/' while the filter already has focus must select the stale
    text instead of inserting a literal slash, so the next keystroke starts
    a fresh query (live-confirmed trap: repeat searches concatenated)."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen.query_one("#settings-category-search", Input).focus()
        await pilot.pause()
        for ch in "theme":
            await pilot.press(ch)
        await pilot.pause()

        await pilot.press("/")
        await pilot.pause()
        search = screen.query_one("#settings-category-search", Input)
        assert search.value == "theme", "literal slash was inserted"

        await pilot.press("s")
        await pilot.pause()
        assert screen.query_one("#settings-category-search", Input).value == "s", (
            "typing after '/' must replace the stale query"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_filter_placeholder_names_categories(request):
    """The placeholder must promise what Enter actually does: open a
    category (the old 'Filter settings (/)' oversold field-level search)."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        search = screen.query_one("#settings-category-search", Input)
        assert search.placeholder == "Filter categories (/)"


# ---- task-1583: inspector clipping + mid-token wraps ----


def test_fold_long_tokens_breaks_at_separators_not_mid_word():
    """Over-long dotted keys break at their separators, never inside a word
    (the 34-char inspector column rendered "crede/ntial_source")."""
    folded = settings_screen_module._fold_long_tokens(
        "api_settings.<provider>.credential_source"
    )
    assert "\n" in folded
    for line in folded.splitlines():
        assert len(line.strip()) <= 26, line
    rejoined = "".join(part.strip() for part in folded.splitlines())
    assert rejoined == "api_settings.<provider>.credential_source"


def test_fold_long_tokens_leaves_short_values_alone():
    """Values that fit the narrow column pass through untouched."""
    assert settings_screen_module._fold_long_tokens("Console") == "Console"
    assert (
        settings_screen_module._fold_long_tokens("chat_defaults.provider")
        == "chat_defaults.provider"
    )
    assert (
        settings_screen_module._fold_long_tokens("no separators here at all")
        == "no separators here at all"
    )


@pytest.mark.asyncio
@private_profile_test
def test_detail_row_folds_long_config_keys(request):
    """_detail_row values with pathological tokens gain fold points."""
    app = _build_test_app()
    screen = SettingsScreen(app)

    row = screen._detail_row("Owns", "api_settings.<provider>.credential_source")

    text = str(row.renderable)
    assert "\n" in text
    assert "credential_source" in text.replace("\n", "").replace(" ", "")


@pytest.mark.asyncio
@private_profile_test
async def test_local_scope_note_is_pinned_outside_scrollable_body(request):
    """The standing local-scope reassurance must live in the pinned header
    region, not as the scroll body's clip-bait last row (8 of 20 critique
    captures cut it mid-sentence: 'Nothing is sent to')."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        note = screen.query_one("#settings-local-scope-note", Static)
        body = screen.query_one("#settings-impact-pane-body")
        assert body not in note.ancestors, (
            "local-scope note is inside the scrollable body"
        )


# ---- task-1585: hygiene batch ----


def test_env_var_summary_reads_unambiguously():
    """'0 present / 19 missing / 19 configured' read as contradictory
    (rescore P3); the summary states the relationship between the counts."""
    from tldw_chatbook.UI.Screens.settings_privacy_security import env_var_summary

    assert (
        env_var_summary(present=0, missing=19, configured=19)
        == "0 of 19 referenced env vars are set (19 unset)"
    )
    assert (
        env_var_summary(present=3, missing=1, configured=4)
        == "3 of 4 referenced env vars are set (1 unset)"
    )


def test_skill_trust_display_drops_raw_enum_prefix():
    """'Skill trust: trust_uninitialized' leaked a raw enum value."""
    from tldw_chatbook.UI.Screens.settings_privacy_security import skill_trust_display

    assert skill_trust_display("trust_uninitialized") == "uninitialized"
    assert skill_trust_display("trusted") == "trusted"


def test_internal_prompts_group_headers_use_display_titles():
    """Raw snake_case group headers (rag_reranker (6)) render as titles."""
    from tldw_chatbook.Widgets.settings_internal_prompts_panel import (
        subsystem_display_title,
    )

    assert subsystem_display_title("rag_reranker") == "RAG reranker"
    assert subsystem_display_title("websearch") == "Web search"
    assert subsystem_display_title("agents") == "Agents"
    assert subsystem_display_title("console") == "Console"


@pytest.mark.asyncio
@private_profile_test
async def test_mode_line_disclaimer_only_on_overview(request):
    """'Runtime controls stay in MCP and ACP' repeated verbatim on all 17
    categories; it orients once on Overview, not as standing noise."""
    app = _build_test_app()
    screen = SettingsScreen(app)

    overview = screen._mode_line_text(
        screen._category_summary_by_id(SettingsCategoryId.OVERVIEW)
    )
    theme = screen._mode_line_text(
        screen._category_summary_by_id(SettingsCategoryId.THEME)
    )
    # TASK-35647, rewritten on purpose: MCP is Settings ▸ Tools & MCP now.
    assert overview == "Mode: Overview | Runtime controls are in Tools & MCP and ACP"
    assert theme == "Mode: Theme"


@pytest.mark.asyncio
@private_profile_test
async def test_save_revert_pair_hidden_on_non_draft_categories(request):
    """Read-only categories showed a permanently-disabled Save/Revert pair
    while Workspaces alone omitted it; the pair now renders only where the
    draft model acts (consistent with the task-1580 footer gating)."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-artifacts")
        screen = _active_destination_screen(host)
        assert not screen.query("#settings-save-category")
        assert not screen.query("#settings-revert-category")

        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        assert screen.query("#settings-save-category")
        assert screen.query("#settings-revert-category")


@pytest.mark.asyncio
@private_profile_test
async def test_workspaces_unselected_card_shows_hint_not_blank(request):
    """With no workspace selected the card area rendered nothing -- a
    near-empty center pane. An instructional hint fills the void."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-workspaces")
        screen = _active_destination_screen(host)
        hint = screen.query_one("#settings-workspace-card-hint", Static)
        assert "Select a workspace" in str(hint.renderable)


# ---- task-1582: text-carried interactive-state affordances ----


@pytest.mark.asyncio
@private_profile_test
async def test_disabled_save_revert_carry_text_annotation(request):
    """Disabled Save/Revert differed from enabled only by dimming (rescore
    P2: low-vision users lose the affordance). The clean-state labels say
    why they are inert; the dirty-state labels return to the plain form."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        save = screen.query_one("#settings-save-category", Button)
        assert save.disabled is True
        assert "no changes" in str(save.label)

        screen._stage_console_default_value("paste_collapse_threshold", 503)
        screen._update_draft_status_widgets(SettingsCategoryId.CONSOLE_BEHAVIOR)
        await pilot.pause()
        save = screen.query_one("#settings-save-category", Button)
        assert save.disabled is False
        assert str(save.label) == "Save (s)"


# ---- task-1586: interactive-control convention ----

_CONVENTION_CSS_ROOT = Path(__file__).resolve().parents[2] / "tldw_chatbook" / "css"


def test_input_focus_bg_token_completes_task_345_contract():
    """$ds-input-focus-bg aliased $ds-surface-raised (= $surface), which
    nullified the settings fields' focus background swap -- the exact
    failure mode task-345's comment documents and fixed for $ds-focus-bg
    but not for this token (critique: no visible focus indicator on
    center-pane fields)."""
    src = (_CONVENTION_CSS_ROOT / "core" / "_variables.tcss").read_text()
    assert "$ds-input-focus-bg: $ds-focus-bg;" in src


def test_compact_inputs_carry_rest_edge_and_focus_edge():
    """The control convention (task-1586): editable fields carry a
    one-column left edge at rest (presence of the edge, not its color, is
    the carrier) and a thick accent edge plus the distinct focus
    background when focused. Left borders cost a column, never a row, so
    the dense one-row forms keep their height."""
    src = (_CONVENTION_CSS_ROOT / "components" / "_forms.tcss").read_text()
    rest = re.search(r"\.settings-compact-input \{[^}]*\}", src)
    focus = re.search(r"\.settings-compact-input:focus \{[^}]*\}", src)
    assert rest and focus
    assert "border-left: solid $ds-control-edge;" in rest.group(0)
    assert "height: $ds-control-height-compact;" in rest.group(0)
    assert "border-left: thick $ds-active-fg;" in focus.group(0)


@pytest.mark.asyncio
@private_profile_test
async def test_compact_input_edge_renders_under_real_bundle(request):
    """Computed-style check: the rest edge actually applies under the real
    CSS bundle (the pytest plain harness cannot see bundle interference)."""
    app = _build_test_app()
    host = StyledSettingsDestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        await _wait_for_selector(
            screen, pilot, "#settings-console-paste-collapse-threshold", timeout=8.0
        )
        field = screen.query_one("#settings-console-paste-collapse-threshold", Input)
        border_style = field.styles.border_left[0]
        assert border_style == "solid", f"rest edge missing: {border_style!r}"


# ---- critique round-3 batch: tasks 1623-1625 and 1711-1713 ----


@pytest.mark.asyncio
@private_profile_test
def test_state_banner_leads_with_persistence_badge(request):
    """Five save models coexist on this screen; the badge names the active
    category's model in the same State-bar position everywhere (task-1717),
    so the footer keys' coming and going stops reading as inconsistency."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    expected = {
        # Capture finding 3 (TASK-33007), rewritten on purpose: a draft
        # category at rest holds no draft, so its clean badge says so.
        SettingsCategoryId.CONSOLE_BEHAVIOR: "No changes · edits save with s",
        SettingsCategoryId.SPLASH_SCREEN: "Auto-saved",
        # TASK-36387, rewritten on purpose: these two badge their category
        # list status ("Applies immediately" and "Read-only here" before).
        SettingsCategoryId.WORKSPACES: "Immediate actions",
        SettingsCategoryId.INTERNAL_PROMPTS: "Per-item Save/Reset",
        SettingsCategoryId.ADVANCED_CONFIG: "Validate, then Save",
        SettingsCategoryId.ARTIFACTS: "Read-only",
        SettingsCategoryId.IMAGE_GENERATION: "Draft — save/revert below",
    }
    for category, badge in expected.items():
        text = screen._category_state_banner_text(category)
        assert text.startswith(f"State: {badge} | "), (category, text)


@pytest.mark.asyncio
@private_profile_test
def test_state_banner_text_has_exactly_one_state_segment(request):
    """TASK-23104: scope strings used to embed their own "State: ..." on top
    of the badge prefix, so domain categories and Overview rendered
    "State: Read-only here | State: Active | ..." -- two contracts colliding
    in one line."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    for category in SettingsCategoryId:
        text = screen._category_state_banner_text(category)
        assert text.count("State:") == 1, (category, text)


@pytest.mark.asyncio
@private_profile_test
async def test_state_banner_dirty_branch_keeps_priority(request):
    """The dirty line keeps the save-model badge and adds the unsaved count
    (TASK-33002.4, rewritten on purpose): it used to replace the badge with
    "Unsaved changes", hiding ADR-303's label exactly when it mattered."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    draft = SettingsDraft(category=SettingsCategoryId.CONSOLE_BEHAVIOR)
    draft.set_value("paste_collapse_threshold", 50, 503)
    screen._settings_drafts[SettingsCategoryId.CONSOLE_BEHAVIOR] = draft
    text = screen._category_state_banner_text(SettingsCategoryId.CONSOLE_BEHAVIOR)
    assert text == (
        "State: Draft — save with s · 1 unsaved · revert with r | "
        "Changes affect global Console fallbacks after save."
    )


@pytest.mark.asyncio
@private_profile_test
async def test_speech_tts_dirty_banner_names_leave_resolution(request):
    """Speech & TTS resolves its draft through the leave modal (task-2708),
    so its dirty banner must not promise the generic 'switching categories
    keeps this draft' contract. TASK-33002.4 (rewritten on purpose): the
    leave wording now sits beside the badge and the panel's field count."""
    from Tests.UI.test_settings_state_line_unsaved_count import _speech_snapshot

    app = _build_test_app()
    screen = SettingsScreen(app)
    screen._category_has_unsaved_changes = lambda category: (
        category is SettingsCategoryId.SPEECH_TTS
    )
    screen._speech_tts_draft_snapshot = _speech_snapshot(
        speed=1.5, providers={"kokoro": {"max_tokens": 600}}
    )
    text = screen._category_state_banner_text(SettingsCategoryId.SPEECH_TTS)
    assert text == (
        "State: Draft — save with s · 2 unsaved | Leaving "
        "Speech & TTS resolves this draft: save or discard first."
    )
    assert "switching categories keeps this draft" not in text


@pytest.mark.asyncio
@private_profile_test
def test_workspaces_banner_names_reversal_paths(request):
    """Workspaces applies immediately; the banner says how each action is
    walked back instead of leaving 'no draft' unexplained (task-1717)."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    text = screen._category_state_banner_text(SettingsCategoryId.WORKSPACES)
    assert "unarchive" in text.lower()


@pytest.mark.asyncio
@private_profile_test
async def test_filter_clears_after_opening_a_match(request):
    """Enter-open used to leave the query behind, pruning the rail to the
    last search's matches for the rest of the session (task-1712)."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen._submit_category_search("console b")
        await pilot.pause()
        await pilot.pause()
        assert screen.active_category == SettingsCategoryId.CONSOLE_BEHAVIOR.value
        assert screen.category_search_query == ""
        assert screen.query_one("#settings-category-search", Input).value == ""
        storage_button = screen.query_one("#settings-category-storage", Button)
        assert storage_button.display, "rail still pruned after open"


def test_fold_prefers_slash_boundaries_over_extension_dots():
    """'~/.config/tldw_cli/config.toml' folded as 'config.' / 'toml' --
    a mid-filename break at the extension dot (task-1623). Slash
    boundaries win; dots only split slash-free over-long chunks."""
    folded = settings_screen_module._fold_long_tokens("~/.config/tldw_cli/config.toml")
    lines = [line.strip() for line in folded.splitlines()]
    assert lines[-1] == "config.toml"
    assert not any(line.endswith("config.") for line in lines)


@pytest.mark.asyncio
@private_profile_test
def test_threshold_field_has_focused_guidance(request):
    """The inspector promised setting-specific guidance on focus; the
    Threshold field answered with the empty fallback (task-1713)."""
    app = _build_test_app()
    screen = SettingsScreen(app)
    screen._active_settings_field_id = "settings-console-paste-collapse-threshold"
    rows = screen._console_behavior_field_guidance_rows()
    assert ("Saved as", "console.paste_collapse_threshold") in rows
    assert all("No field-specific guidance" not in value for _, value in rows)


@pytest.mark.asyncio
@private_profile_test
def test_model_thinking_visibility_has_search_guidance_and_device_ownership(request):
    app = _build_test_app()
    screen = SettingsScreen(app)
    screen._active_settings_field_id = "settings-console-show-model-thinking"

    rows = screen._console_behavior_field_guidance_rows()
    ownership = screen._ownership_record(SettingsCategoryId.CONSOLE_BEHAVIOR)

    assert screen._top_field_match(
        "model thinking", SettingsCategoryId.CONSOLE_BEHAVIOR
    ) == ("settings-console-show-model-thinking", "Show model thinking")
    assert ("Saved as", "console.show_model_thinking") in rows
    assert any("Presentation only" in value for _, value in rows)
    assert "console.show_model_thinking" in ownership.owns_config_sections
    assert "console.thinking_history_policy_default" in ownership.owns_config_sections


@pytest.mark.asyncio
@private_profile_test
async def test_numeric_labels_carry_units(request):
    """'Threshold 50' and friends were unit-less mystery numerics; the
    widened label column carries the unit (task-1713)."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)
        assert "Threshold (chars)" in text
        assert "Display cap (chars)" in text


@pytest.mark.asyncio
@private_profile_test
async def test_inspector_overflow_hint_matches_body_overflow(request):
    """The reserved fold-indicator row shows exactly when the inspector
    body has more content than its viewport (task-1623)."""
    app = _build_test_app()
    host = StyledSettingsDestinationHarness(app, "settings")
    async with host.run_test(size=(190, 40)) as pilot:
        await _open_settings_category(pilot, "#settings-category-privacy-security")
        screen = _active_destination_screen(host)
        for _ in range(6):
            await pilot.pause()
        body = screen.query_one("#settings-impact-pane-body", VerticalScroll)
        hint = screen.query_one("#settings-impact-overflow-hint", Static)
        overflows = body.virtual_size.height > body.container_size.height
        assert hint.display == overflows
        assert overflows, "expected Privacy inspector to overflow a 40-row harness"


@pytest.mark.asyncio
@private_profile_test
async def test_every_category_renders_the_state_banner(request):
    """task-1717 AC: the persistence badge appears in the same State-bar
    position on EVERY category -- the four own-persistence categories
    (Theme, Splash, Internal Prompts, Image Gen) and Workspaces previously
    skipped the banner entirely, so their save contract was unlabeled."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        for summary in screen._category_summaries():
            screen._select_category(summary.category.value)
            await pilot.pause()
            await pilot.pause()
            # TASK-23104: exactly ONE banner -- Overview and the domain
            # categories used to compose a second in-card copy on top of
            # the pinned one, doubling the save-contract line.
            banners = screen.query(".settings-state-banner")
            if summary.category is SettingsCategoryId.THEME:
                # TASK-32948: Theme opens on the picker, whose Use/Try/Revert
                # carry their own save contract -- no pinned banner there.
                assert len(banners) == 0, [str(b.renderable) for b in banners]
                continue
            assert len(banners) == 1, (
                summary.category,
                [str(b.renderable) for b in banners],
            )
            banner_text = str(banners.first(Static).renderable)
            assert banner_text.startswith("State: "), summary.category
            assert banner_text.count("State:") == 1, (summary.category, banner_text)


# ---- critique round-4 batch: tasks 1644 and 1714-1716 ----


@pytest.mark.asyncio
@private_profile_test
def test_field_search_surfaces_category_and_names_the_field(request):
    """Field search surfaces the owning category and names the field.

    task-1715: typing a setting's visible name ("threshold") must surface
    its category, with the echo line promising the field-level landing.
    """
    app = _build_test_app()
    screen = SettingsScreen(app)

    matches = screen._filtered_category_summaries("threshold")

    assert any(s.category is SettingsCategoryId.CONSOLE_BEHAVIOR for s in matches)
    status = screen._category_search_status_text("threshold")
    assert "Console Behavior › Threshold (chars)" in status


@pytest.mark.asyncio
@private_profile_test
async def test_field_search_enter_focuses_the_field(request):
    """Enter on a field match focuses that field.

    task-1715: opening the category is not enough -- landing focus on the
    matched field is what fires its inspector guidance.
    """
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen._submit_category_search("threshold")
        for _ in range(8):
            await pilot.pause()
        assert screen.active_category == SettingsCategoryId.CONSOLE_BEHAVIOR.value
        focused = host.focused
        assert focused is not None and focused.id == (
            "settings-console-paste-collapse-threshold"
        ), f"focused={focused!r}"


@pytest.mark.asyncio
@private_profile_test
def test_search_finds_reduce_motion_with_scope_text(request):
    """TASK-23109: 'reduce motion' (the critique's unfindable setting) must
    surface Appearance, and the echo line must carry category and group."""
    app = _build_test_app()
    screen = SettingsScreen(app)

    matches = screen._filtered_category_summaries("reduce motion")

    assert matches and matches[0].category is SettingsCategoryId.APPEARANCE
    status = screen._category_search_status_text("reduce motion")
    assert "Appearance › Reduce motion (Interface)" in status


@pytest.mark.asyncio
@private_profile_test
def test_search_ambiguous_theme_disambiguates_with_scope(request):
    """TASK-23109: 'theme' hits the Theme category and Appearance's Theme
    setting; the results line names both with their scopes instead of a
    bare-title coin flip."""
    app = _build_test_app()
    screen = SettingsScreen(app)

    status = screen._category_search_status_text("theme")

    assert "Enter opens Theme (Interface)" in status
    assert "Next: " in status, status
    matches = screen._filtered_category_summaries("theme")
    assert any(s.category is SettingsCategoryId.APPEARANCE for s in matches)


@pytest.mark.asyncio
@private_profile_test
async def test_search_enter_focuses_reduce_motion(request):
    """TASK-23109 journey: Enter on 'reduce motion' opens Appearance with
    the Reduce motion control focused."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen._submit_category_search("reduce motion")
        for _ in range(8):
            await pilot.pause()
        assert screen.active_category == SettingsCategoryId.APPEARANCE.value
        focused = host.focused
        assert focused is not None and focused.id == (
            "settings-appearance-reduce-motion"
        ), f"focused={focused!r}"


@pytest.mark.asyncio
@private_profile_test
async def test_search_description_tier_match_still_lands_on_the_field(request):
    """Review finding 2 (TASK-23109): a description-tier category match with
    a matching field keeps task-1715's field landing -- only own-TITLE
    matches open the category plainly."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen._submit_category_search("context window")
        for _ in range(10):
            await pilot.pause()
        assert screen.active_category == SettingsCategoryId.PROVIDERS_MODELS.value
        focused = host.focused
        assert focused is not None and focused.id == (
            "settings-model-context-window"
        ), f"focused={focused!r}"


@pytest.mark.asyncio
@private_profile_test
async def test_search_token_keeps_its_pre_existing_intra_category_landing(request):
    """Review finding 13 (TASK-23109): completing the index appends rows, so
    the intra-category winner must stay order-stable -- '/token' lands on
    'Conversation max tokens', not the swept-in 'Token budget (per run)'."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen._submit_category_search("token")
        for _ in range(10):
            await pilot.pause()
        assert screen.active_category == SettingsCategoryId.CONSOLE_BEHAVIOR.value
        focused = host.focused
        assert focused is not None and focused.id == (
            "settings-console-context-budget-tokens"
        ), f"focused={focused!r}"


@pytest.mark.asyncio
@private_profile_test
async def test_search_landing_expands_enclosing_collapsibles(request):
    """Review finding 3a (TASK-23109): a field inside Collapsible(collapsed)
    must be expanded and focused, not given focus at zero region."""
    from textual.widgets import Collapsible

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen._submit_category_search("temperature")
        for _ in range(12):
            await pilot.pause()
        assert screen.active_category == SettingsCategoryId.PROVIDERS_MODELS.value
        focused = host.focused
        assert focused is not None and focused.id == (
            "settings-model-profile-temperature"
        ), f"focused={focused!r}"
        for node in focused.ancestors:
            if isinstance(node, Collapsible):
                assert node.collapsed is False, "landing left the fold closed"
        assert focused.region.height > 0, "focused field has zero region"


@pytest.mark.asyncio
@private_profile_test
async def test_search_next_segment_is_dropped_on_short_terminals(request):
    """Review finding 15 (TASK-23109): at 24 rows the fully scoped status
    line wrapped to ~5 rail rows, pushing matches below the fold -- the
    '| Next:' segment is dropped below the height threshold and kept on
    full-size terminals."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(110, 24)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        short = screen._category_search_status_text("theme")
        assert "Enter opens Theme (Interface)" in short
        assert "Next:" not in short, short

    host_tall = DestinationHarness(_build_test_app(), "settings")
    async with host_tall.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host_tall)
        tall = screen._category_search_status_text("theme")
        assert "Next: Appearance › Theme (Interface)" in tall, tall


@pytest.mark.asyncio
@private_profile_test
async def test_search_landing_on_disabled_field_explains_instead_of_no_op(request):
    """Review finding 3b (TASK-23109): .focus() is a silent no-op on a
    disabled widget -- the landing must open the category and say why in
    the status line instead."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        # The RENDERED row label (review finding 8 fixed the index's stale
        # "Preferred Library rail width" phrasing).
        target_label = "Preferred rail width"
        screen._submit_category_search(target_label)
        for _ in range(10):
            await pilot.pause()
        assert screen.active_category == SettingsCategoryId.APPEARANCE.value
        target = screen.query_one("#settings-appearance-library-media-library-width")
        assert target.disabled, "precondition: width input disabled by default"
        focused = host.focused
        assert focused is None or focused.id != target.id
        status = str(
            screen.query_one("#settings-category-search-status", Static).renderable
        )
        assert "disabled right now" in status, status
        assert target_label in status, status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "field_id"),
    (
        ("Seed", "settings-model-profile-seed"),
        ("Min P", "settings-model-profile-min-p"),
    ),
)
@private_profile_test
async def test_search_landing_on_a_row_hidden_for_the_provider_says_so(
    request, query, field_id
):
    """TASK-33001.2: '/' for a sampler the Anthropic request drops opens
    Providers & Models without focusing the hidden, disabled row, and the
    status says the row is hidden for this provider -- not 'enable the option
    that controls it', which no option can do."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "anthropic",
        "model": "claude-sonnet-4-5",
    }
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen._submit_category_search(query)
        for _ in range(10):
            await pilot.pause()

        assert screen.active_category == SettingsCategoryId.PROVIDERS_MODELS.value
        target = screen.query_one(f"#{field_id}")
        assert target.disabled
        focused = host.focused
        assert focused is None or focused.id != field_id
        status = str(
            screen.query_one("#settings-category-search-status", Static).renderable
        )
        assert status == (
            f"'{query}' is hidden for this provider and model: its requests "
            "do not carry it."
        ), status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "field_id"),
    (
        (
            "Folder Files tree pane",
            "settings-appearance-library-notes-files-tree-open",
        ),
        (
            "Folder Files tree width",
            "settings-appearance-library-notes-files-tree-width",
        ),
    ),
)
@private_profile_test
async def test_field_search_finds_and_focuses_folder_files_tree_controls(
    request, query, field_id
):
    """Folder Files controls are searchable and receive landing focus."""
    app = _build_test_app()
    app.app_config["library"]["reader"]["custom_widths_enabled"] = True
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        assert screen._top_field_match(query, SettingsCategoryId.APPEARANCE) == (
            field_id,
            query,
        )
        screen._submit_category_search(query)
        for _ in range(8):
            await pilot.pause()

        assert screen.active_category == SettingsCategoryId.APPEARANCE.value
        focused = host.focused
        assert focused is not None and focused.id == field_id, f"focused={focused!r}"


@pytest.mark.asyncio
@private_profile_test
async def test_state_banner_is_pinned_outside_detail_scroll(request):
    """The State banner is pinned outside the detail scroll body.

    task-1716: the persistence badge is the save-contract carrier, so it
    must not scroll away with the category content (RAG showed no State
    line at all in the round-4 evidence).
    """
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-library-rag")
        # Library/RAG starts the off-thread index-status worker; let it end
        # inside run_test so teardown can retire the app (TASK-36381).
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        banner = screen.query_one("#settings-category-state-banner", Static)
        body = screen.query_one("#settings-detail-pane-body")
        assert body not in banner.ancestors, "State banner is inside the scroll body"


@pytest.mark.asyncio
@private_profile_test
def test_t_hint_uses_each_categorys_real_verb(request):
    """The t hint names each category's real verb.

    task-1714: "t test category" named an abstraction while the on-page
    buttons say Check/Validate/Test.
    """
    app = _build_test_app()
    screen = SettingsScreen(app)
    expected = {
        SettingsCategoryId.PROVIDERS_MODELS: "test provider",
        SettingsCategoryId.STORAGE: "check storage",
        SettingsCategoryId.PRIVACY_SECURITY: "check privacy",
        SettingsCategoryId.DIAGNOSTICS: "validate config",
    }
    for category, verb in expected.items():
        screen.active_category = category.value
        entries = screen._footer_shortcut_entries()
        assert ("t", verb) in entries, (category, entries)


def test_toast_severity_variants_pin_the_left_edge():
    """Every toast severity variant pins its own left edge.

    task-1644: Textual's stock severity styling is a border-left OUTER
    stripe, so each variant must pin a round left edge or the stripe
    resurfaces (DESIGN.md Don'ts).
    """
    src = (
        (_CONVENTION_CSS_ROOT.parent / "css" / "core" / "_base.tcss").read_text()
        if False
        else (
            Path(__file__).resolve().parents[2]
            / "tldw_chatbook"
            / "css"
            / "core"
            / "_base.tcss"
        ).read_text()
    )
    for sev in ("-information", "-warning", "-error", "-success"):
        block = src.split(f"Toast.{sev} {{", 1)[1].split("}", 1)[0]
        assert "border-left: round" in block, sev


@pytest.mark.asyncio
@private_profile_test
async def test_reassurance_short_line_off_overview(request):
    """The long reassurance paragraph is Overview-only.

    task-1714: elsewhere a single line keeps the local-first promise
    without eating pinned inspector rows on all 23 categories.
    """
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        assert "Manual sync yourself" in _visible_text(screen)
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        text = _visible_text(screen)
        assert "Local-only: saves write your config file." in text
        assert "Manual sync yourself" not in text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_front_door_is_four_status_rows_with_open_affordances(
    request,
):
    """task-1369: the Overview landing card leads with at most four primary
    status rows, each with an Open-category affordance (the sync row carries
    the manual sync controls); the handoff detail and ownership table sit
    behind collapsed disclosures."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        for row_id in (
            "#settings-overview-configuration",
            "#settings-overview-last-connection-test",
            "#settings-overview-storage-privacy",
            "#settings-overview-sync",
        ):
            assert screen.query_one(row_id, Static)

        for button_id in (
            "#settings-overview-open-providers-models",
            "#settings-overview-open-storage",
            "#settings-overview-open-privacy-security",
        ):
            assert screen.query_one(button_id, Button)

        # Manual sync controls stay on the front door.
        assert screen.query_one("#settings-manual-sync-preview", Button)
        assert screen.query_one("#settings-manual-sync-run", Button)

        sync_details = screen.query_one("#settings-overview-sync-details", Collapsible)
        ownership_details = screen.query_one(
            "#settings-overview-ownership-details", Collapsible
        )
        assert sync_details.collapsed is True
        assert ownership_details.collapsed is True

        # The collapsed detail rows still compose (screen readers / search).
        card_text = " ".join(
            str(widget.renderable)
            for widget in screen.query_one("#settings-overview-card").query(Static)
        )
        assert "Manual sync" in card_text
        assert "Where changes happen" in card_text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_status_reports_not_ready_without_credential(
    request,
    monkeypatch,
):
    """TASK-31805: the Overview 'Status:' reflects send-path readiness.

    The status must derive from the SAME check the send path uses
    (``get_provider_readiness`` / ``resolve_provider_api_key``), not the mere
    presence of a provider/model name. A profile with a selected provider but
    no API key must read 'Status: Not ready · no key' -- an identity
    echo ("Status: OpenAI / gpt-4.1") implied usability while an actual send
    failed with "OpenAI API Key is required but not found."

    TASK-33005 capture checkpoint (rewritten on purpose): the status now
    speaks the one readiness vocabulary, "Not ready: Missing API key" ->
    "Not ready · no key".
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    api_settings = app.app_config.setdefault("api_settings", {})
    api_settings.setdefault("openai", {})["api_key"] = ""
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        config_text = str(
            screen.query_one("#settings-overview-configuration", Static).renderable
        )
        assert "; Status: Not ready · no key" in config_text
        # The provider/model identity still shows; only the honesty of the
        # trailing Status verdict changed.
        assert "OpenAI / gpt-4.1" in config_text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_status_reports_ready_with_credential(
    request, monkeypatch
):
    """Paired arm: a resolvable API key reads 'Status: Ready · not tested'
    (TASK-33005 capture checkpoint, rewritten on purpose from "Ready")."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    api_settings = app.app_config.setdefault("api_settings", {})
    api_settings.setdefault("openai", {})["api_key"] = (
        "sk-test-overview-ready-0123456789"
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        config_text = str(
            screen.query_one("#settings-overview-configuration", Static).renderable
        )
        assert config_text.endswith("; Status: Ready · not tested")
        assert "Not ready" not in config_text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_status_reports_not_ready_without_model(
    request, monkeypatch
):
    """Qodo #2 (TASK-31805): credential present but no model -> not-ready.

    A credential-only check would return Ready here while the Overview
    identity renders "not selected" and the send gateway blocks with "Select
    a model before sending." The Overview 'Status:' must agree with the send
    path for BOTH missing-key AND missing-model, so this reports 'Not ready ·
    no model' (TASK-33005 capture checkpoint, rewritten on purpose from "Not
    ready: Select a model").

    TASK-33005.15 (rewritten on purpose): the provider table's model is
    blanked too, since a new chat falls back to it (and the Overview with it).
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    # Valid credential resolves, but NO model is selected anywhere.
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": ""}
    api_settings = app.app_config.setdefault("api_settings", {})
    api_settings.setdefault("openai", {})["api_key"] = (
        "sk-test-overview-nomodel-0123456789"
    )
    api_settings["openai"]["model"] = ""
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        config_text = str(
            screen.query_one("#settings-overview-configuration", Static).renderable
        )
        assert "; Status: Not ready · no model" in config_text
        # The identity half shows the model is unselected, matching the status.
        assert "not selected" in config_text
        # Must NOT read a bare "Ready" verdict.
        assert "; Status: Ready" not in config_text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_status_reads_a_refused_test_as_the_console_does(
    request,
):
    """TASK-33005 capture checkpoint (capture 03): Overview read "Status:
    Ready" right above "Last connection test: Readiness: Not ready · refused
    :9199". The status line reads the shared connection evidence, in the
    Console's words, so the two can never disagree."""
    from tldw_chatbook.Chat.console_session_settings import (
        build_console_settings_readiness,
        build_target_default_console_session_settings,
        console_send_connection,
        readiness_words,
    )
    from tldw_chatbook.Chat.provider_test_evidence import (
        ProviderProbeResult,
        ProviderTestEvidenceStore,
        shared_connection_evidence,
    )

    app = _build_test_app()
    config = app.app_config
    config["chat_defaults"] = {"provider": "llama_cpp", "model": "model-a"}
    config.setdefault("api_settings", {})["llama_cpp"] = {
        "api_url": "http://127.0.0.1:9199",
        "model": "model-a",
    }
    host = DestinationHarness(app, "settings")
    store = ProviderTestEvidenceStore(lambda: host)
    store.settle(
        store.begin(
            console_send_connection(
                build_target_default_console_session_settings(
                    config, "llama_cpp", "model-a"
                ),
                app_config=config,
            )
        ),
        ProviderProbeResult("unreachable", (), "connection_refused"),
    )
    console_word = readiness_words(
        build_console_settings_readiness(
            build_target_default_console_session_settings(
                config, "llama_cpp", "model-a"
            ),
            app_config=config,
            connection_evidence=shared_connection_evidence(lambda: host),
        )
    )
    assert console_word == "Not ready · refused :9199"

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        config_text = str(
            screen.query_one("#settings-overview-configuration", Static).renderable
        )
        assert config_text.endswith(f"; Status: {console_word}"), config_text


def _new_console_chat_words(config, host) -> tuple[object, str]:
    """What a new Console chat (Ctrl+T, no control selection) starts on, and
    its readiness word: the real session-default path."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_session_settings import (
        build_console_settings_readiness,
        readiness_words,
    )
    from tldw_chatbook.Chat.provider_test_evidence import shared_connection_evidence
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    control = SimpleNamespace(
        _persisted_chat_defaults=lambda: config["chat_defaults"],
        _console_control_provider=None,
        _console_control_model=None,
    )
    session = SimpleNamespace(
        _effective_console_provider_model=lambda: (
            ChatScreen._effective_console_provider_model(control)
        ),
        _provider_readiness_app_config=lambda: config,
        _console_default_settings_memo=None,
    )
    settings = ConsoleSessionController._default_console_session_settings(session)
    readiness = build_console_settings_readiness(
        settings,
        app_config=config,
        connection_evidence=shared_connection_evidence(lambda: host),
    )
    return settings, readiness_words(readiness)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_and_a_new_chat_agree_on_a_provider_table_model(
    request, monkeypatch
):
    """TASK-33005.15 AC#1: with a blank chat-default model and a model in the
    provider table, the Overview read "OpenAI / not selected; Status: Not
    ready · no model" while a new Console chat took the table's model and read
    Ready. Both now name the table's model and give the same words."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": ""}
    app.app_config.setdefault("api_settings", {})["openai"] = {
        "api_key": "sk-test-overview-table-0123456789",
        "model": "gpt-4.1-mini",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        config_text = str(
            screen.query_one("#settings-overview-configuration", Static).renderable
        )
        new_chat, word = _new_console_chat_words(
            screen._provider_readiness_app_config(), host
        )

    assert (new_chat.provider, new_chat.model) == ("openai", "gpt-4.1-mini")
    assert word == "Ready · not tested"
    assert config_text.endswith(f"OpenAI / gpt-4.1-mini; Status: {word}"), config_text


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_status_follows_evidence_settled_elsewhere(request):
    """TASK-33005.15 AC#2: a connection test settled elsewhere (here straight
    on the shared evidence, as a Console probe settles) never reached the
    Overview's Status until the next visit. The existing 0.25 s readiness
    poll now keys on the evidence revision: with that poll stopped nothing
    repaints the line (no other timer does), and its next tick does. Whole-PR
    review: that tick repainted the Status only, so "refused :9199" sat above
    "Last connection test: Configuration check has not run." until a revisit;
    it repaints the test row beside it too."""
    from tldw_chatbook.Chat.console_session_settings import (
        build_target_default_console_session_settings,
        console_send_connection,
    )
    from tldw_chatbook.Chat.provider_test_evidence import (
        ProviderProbeResult,
        ProviderTestEvidenceStore,
    )

    app = _build_test_app()
    config = app.app_config
    config["chat_defaults"] = {"provider": "llama_cpp", "model": "model-a"}
    config.setdefault("api_settings", {})["llama_cpp"] = {
        "api_url": "http://127.0.0.1:9199",
        "model": "model-a",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        def status() -> str:
            row = screen.query_one("#settings-overview-configuration", Static)
            return str(row.renderable)

        def last_test() -> str:
            row = screen.query_one("#settings-overview-last-connection-test", Static)
            return str(row.renderable)

        assert status().endswith("; Status: Ready · not tested"), status()
        screen._subscription_readiness_timer.stop()
        live = screen._provider_readiness_app_config()
        store = ProviderTestEvidenceStore(lambda: host)
        store.settle(
            store.begin(
                console_send_connection(
                    build_target_default_console_session_settings(
                        live, "llama_cpp", "model-a"
                    ),
                    app_config=live,
                )
            ),
            ProviderProbeResult("unreachable", (), "connection_refused"),
        )
        await pilot.pause(0.6)
        unpolled, unpolled_test = status(), last_test()
        screen._poll_subscription_readiness()  # the existing poll's next tick
        await pilot.pause()
        polled, polled_test = status(), last_test()

    assert unpolled.endswith("; Status: Ready · not tested"), unpolled
    assert unpolled_test.endswith(": Configuration check has not run."), unpolled_test
    assert polled.endswith("; Status: Not ready · refused :9199"), polled
    assert polled_test.startswith(
        "Last connection test: Readiness: Not ready · refused :9199"
    ), polled_test


@pytest.mark.asyncio
@private_profile_test
async def test_settings_identity_row_follows_the_key_check_row_on_a_poll_tick(
    request,
):
    """TASK-33005.7 AC#1 with TASK-33005.15's poll: evidence settled elsewhere
    repainted the Key check row on the next readiness poll tick, but the
    "Provider readiness: P / M — <word>" row beside it kept the old word
    ("Ready · not tested" beside "Not ready · refused :9199"). One tick now
    writes both rows from one verdict."""
    from tldw_chatbook.Chat.console_session_settings import (
        build_target_default_console_session_settings,
        console_send_connection,
    )
    from tldw_chatbook.Chat.provider_test_evidence import (
        ProviderProbeResult,
        ProviderTestEvidenceStore,
    )

    app = _build_test_app()
    config = app.app_config
    config["chat_defaults"] = {"provider": "llama_cpp", "model": "model-a"}
    config.setdefault("api_settings", {})["llama_cpp"] = {
        "api_url": "http://127.0.0.1:9199",
        "model": "model-a",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(211, 44)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)

        def rows() -> tuple[str, str]:
            return tuple(
                str(screen.query_one(selector, Static).renderable)
                for selector in (
                    "#settings-provider-readiness",
                    "#settings-provider-inspector-readiness",
                )
            )

        screen._subscription_readiness_timer.stop()
        live = screen._provider_readiness_app_config()
        store = ProviderTestEvidenceStore(lambda: host)
        store.settle(
            store.begin(
                console_send_connection(
                    build_target_default_console_session_settings(
                        live, "llama_cpp", "model-a"
                    ),
                    app_config=live,
                )
            ),
            ProviderProbeResult("unreachable", (), "connection_refused"),
        )
        screen._poll_subscription_readiness()  # the existing poll's next tick
        await pilot.pause()
        key_check, identity = rows()

    assert key_check == "Not ready · refused :9199", key_check
    assert identity == f"Provider readiness: llama.cpp / model-a — {key_check}"


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_names_an_unsaved_draft_apart_from_the_saved_pair(
    request, monkeypatch
):
    """TASK-33005.15 AC#4 (Settings UX review 2026-10-14, B5): the Overview
    showed an unsaved Providers & Models draft as the Configuration, with its
    Status. Both describe the saved pair; the draft is named after them."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    app.app_config.setdefault("api_settings", {})["openai"] = {
        "api_key": "sk-test-overview-draft-0123456789",
        "model": "gpt-4.1",
    }
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        def configuration() -> str:
            rows = screen._settings_overview_presentation().primary_rows
            return next(row.value for row in rows if row.key == "configuration")

        saved = configuration()
        screen._stage_provider_value("model_profile_temperature", "0.3")
        tuned = configuration()
        screen._stage_provider_value("model", "gpt-4.1-mini")
        drafted = configuration()

    assert saved == "OpenAI / gpt-4.1; Status: Ready · not tested", saved
    # Whole-PR review: a Temperature edit repeated the saved pair as the draft.
    assert tuned == f"{saved}; Unsaved Providers & Models edits", tuned
    assert drafted == f"{saved}; Unsaved draft: OpenAI / gpt-4.1-mini", drafted


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_open_category_buttons_switch_category(request):
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        await pilot.click("#settings-overview-open-storage")
        await pilot.pause()
        assert screen.active_category == SettingsCategoryId.STORAGE.value

        await _open_settings_category(pilot, "#settings-category-overview")
        await pilot.click("#settings-overview-open-privacy-security")
        await pilot.pause()
        screen = _active_destination_screen(host)
        assert screen.active_category == SettingsCategoryId.PRIVACY_SECURITY.value

        await _open_settings_category(pilot, "#settings-category-overview")
        await pilot.click("#settings-overview-open-providers-models")
        await pilot.pause()
        screen = _active_destination_screen(host)
        assert screen.active_category == SettingsCategoryId.PROVIDERS_MODELS.value


@pytest.mark.asyncio
@private_profile_test
async def test_settings_invalid_input_keeps_error_tint_while_focused(request):
    """task-1369: .settings-invalid-input:focus used to restyle to the normal
    surface, hiding the error marker exactly while the user edits the field."""
    app = _build_test_app()
    host = StyledSettingsDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-providers-models")
        screen = _active_destination_screen(host)
        # TASK-33007.3, rewritten on purpose: the visible one-row Model field
        # is the picker's (#settings-model-value is a hidden adapter).
        model_input = screen.query_one("#model-search-picker-input", Input)
        model_input.add_class("settings-invalid-input")
        await pilot.pause()

        unfocused_background = model_input.styles.background
        assert unfocused_background is not None
        assert unfocused_background.a < 1, "unfocused invalid input lost its error tint"

        model_input.focus()
        await pilot.pause()
        assert model_input.has_focus
        focused_background = model_input.styles.background
        assert focused_background is not None
        assert focused_background.a < 1, (
            "focused invalid input restyled to the normal surface"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_manual_sync_dialog_readable_fallback_when_counts_unloaded(
    request,
):
    """Wait for preview readiness and keep confirmation copy readable."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)
        screen.manual_sync_rows = screen._manual_sync_loading_rows()
        await pilot.pause()
        assert dict(screen.manual_sync_rows)["Pending outgoing"] == "Loading"

        assert screen.query_one("#settings-manual-sync-run", Button).disabled
        await pilot.click("#settings-manual-sync-run")
        await pilot.pause()
        assert host.screen is screen

        screen._active_sync_scope = lambda: {
            "server_profile_id": "home",
            "authenticated_principal_id": "account",
            "workspace_scope": None,
        }
        app.manual_sync_control_service = SimpleNamespace(
            preview=lambda **_: ManualSyncPreview(
                "ready",
                True,
                0,
                {},
                "Ready",
                profile={
                    "profile_mode": "local_first_sync",
                    "dataset_id": "personal",
                    "device_id": "device",
                },
            )
        )
        screen.manual_sync_rows = (
            ("Manual sync status", "ready"),
            ("Pending outgoing", "unknown"),
        )
        await pilot.pause()
        assert not screen.query_one("#settings-manual-sync-run", Button).disabled
        await pilot.click("#settings-manual-sync-run")
        await pilot.pause()

        dialog = host.screen
        assert isinstance(dialog, ConfirmationDialog)
        assert "Sync will push all pending changes." in dialog.message
        assert "unknown" not in dialog.message
        assert "Loading" not in dialog.message


@pytest.mark.bootstrap_profile
def test_settings_screen_resume_skips_refresh_while_manual_sync_run_in_flight(
    monkeypatch,
):
    """task-1369: popping the confirm dialog resumes the screen; while the
    run worker is in flight the resume must not overwrite the 'running' rows."""
    refresh_calls = 0

    def fake_refresh(self):
        nonlocal refresh_calls
        refresh_calls += 1

    monkeypatch.setattr(SettingsScreen, "_queue_sync_rows_refresh", fake_refresh)
    screen = SettingsScreen(_build_test_app())

    screen.on_screen_resume()
    assert refresh_calls == 1

    screen._manual_sync_run_in_flight = True
    screen.on_screen_resume()
    assert refresh_calls == 1


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_disclosures_stay_expanded_across_sync_row_recompose(
    request,
):
    """An expanded Overview disclosure survives a sync-row change -- the user
    expands it precisely to watch a sync run.

    task-1369 (review) pinned this when the sync rows were `recompose=True`
    reactives that rebuilt the Collapsibles and had to restore their state.
    task-15475 made the rows their own region, so the Collapsibles are not
    rebuilt at all: the property is now structural, and this test asserts
    that stronger fact (same widget instances) alongside the outcome."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings_mount_storm(pilot)
        screen = _active_destination_screen(host)

        sync_details = screen.query_one("#settings-overview-sync-details", Collapsible)
        ownership_details = screen.query_one(
            "#settings-overview-ownership-details", Collapsible
        )
        sync_details.collapsed = False
        ownership_details.collapsed = False
        await pilot.pause()

        # A sync-row state change (e.g. the confirm callback's "running" rows).
        screen.manual_sync_rows = (
            ("Manual sync status", "running"),
            (
                "Manual sync result",
                "Manual Sync is running after explicit user request.",
            ),
            ("Pending outgoing", "Refreshing"),
        )
        await pilot.pause()
        await pilot.pause()

        rebuilt_sync = screen.query_one("#settings-overview-sync-details", Collapsible)
        rebuilt_ownership = screen.query_one(
            "#settings-overview-ownership-details", Collapsible
        )
        assert rebuilt_sync is sync_details, (
            "the sync rows own their own region now; the Collapsible around "
            "them must not be rebuilt"
        )
        assert rebuilt_ownership is ownership_details
        assert rebuilt_sync.collapsed is False
        assert rebuilt_ownership.collapsed is False
        # ...and the rows themselves did update.
        assert "running" in _visible_text(screen)


@pytest.mark.asyncio
async def test_settings_manual_sync_run_token_guards_stale_worker_finally():
    """task-1369 (review): a stale (cancelled) run worker's finally must not
    clear the in-flight flag of a newer confirmed run."""
    screen = SettingsScreen(SimpleNamespace(app_config={}))
    worker_fn = SettingsScreen.__dict__["_manual_sync_run_worker"]
    wrapped = getattr(worker_fn, "__wrapped__", worker_fn)

    # Run 2 is the latest confirmed run and is still in flight.
    screen._manual_sync_run_token = 2
    screen._manual_sync_run_in_flight = True

    # Stale worker 1 lands its finally first: flag must survive.
    await wrapped(screen, 1)
    assert screen._manual_sync_run_in_flight is True

    # The current worker's finally clears it.
    await wrapped(screen, 2)
    assert screen._manual_sync_run_in_flight is False


@private_profile_test
@pytest.mark.asyncio
async def test_settings_advanced_config_backup_load_never_clobbers_unsaved_typing(
    request, monkeypatch, tmp_path
):
    """TASK-19559: retained-session backup completion must preserve live typing."""
    config_path = Path(os.environ["TLDW_CONFIG_PATH"])
    current_text = '[chat_defaults]\nprovider = "OpenAI"\n'
    backup_text = '[chat_defaults]\nprovider = "Ollama"\n'
    await asyncio.to_thread(config_path.write_text, current_text, encoding="utf-8")
    await asyncio.to_thread(
        config_path.with_suffix(".toml.bak").write_text, backup_text, encoding="utf-8"
    )
    started, release = threading.Event(), threading.Event()
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _open_settings_category(pilot, "#settings-category-advanced-config")
        await host.workers.wait_for_complete()
        screen = _active_destination_screen(host)
        editor = screen.query_one("#settings-advanced-config-editor", TextArea)
        model = screen._raw_config_model()
        original_read = model.adapter.read_backup_serialized

        def gated_read():
            started.set()
            assert release.wait(_BACKUP_LOAD_WORKER_RELEASE_TIMEOUT_SECONDS)
            return original_read()

        monkeypatch.setattr(model.adapter, "read_backup_serialized", gated_read)
        try:
            await pilot.click("#settings-advanced-load-backup")
            assert await asyncio.to_thread(
                started.wait, _BACKUP_LOAD_EVENT_WAIT_SECONDS
            )
            editor.focus()
            editor.move_cursor(editor.document.end)
            await pilot.press("z")
            typed_text = editor.text
            assert typed_text != current_text
        finally:
            release.set()
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert editor.text == typed_text
        assert backup_text not in editor.text
        assert "not applied" in model.result
        assert "Newer edits kept" in model.result
        assert model.state.validated_revision is None


async def _dirty_theme_editor(screen, pilot):
    await _wait_for_selector(screen, pilot, "#settings-theme-editor", timeout=8.0)
    for _ in range(6):
        await pilot.pause()
    editor = await open_theme_editor(pilot.app, pilot)
    editor.query_one("#settings-theme-color-primary", Input).value = "#123456"
    for _ in range(6):
        await pilot.pause()
    assert screen.theme_editor_modified is True
    return editor


async def _leave_theme_and_choose(screen, pilot, button_id: str) -> None:
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    screen._select_category(SettingsCategoryId.APPEARANCE.value)
    for _ in range(6):
        await pilot.pause()
    assert isinstance(pilot.app.screen, ThemeLeaveModal)
    assert screen.active_category == SettingsCategoryId.THEME.value
    await pilot.click(button_id)
    await pilot.app.workers.wait_for_complete()
    for _ in range(6):
        await pilot.pause()


@pytest.mark.asyncio
@private_profile_test
async def test_theme_leave_with_unsaved_edits_stay_keeps_category_and_edit(request):
    """TASK-32941: leaving Theme with edits asks first; Stay keeps both."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-theme")
        screen = _active_destination_screen(host)
        editor = await _dirty_theme_editor(screen, pilot)

        await _leave_theme_and_choose(screen, pilot, "#settings-theme-leave-stay")
        assert screen.active_category == SettingsCategoryId.THEME.value
        assert screen.theme_editor_modified is True
        assert editor.is_mounted
        assert (
            editor.query_one("#settings-theme-color-primary", Input).value == "#123456"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_theme_leave_with_unsaved_edits_discard_clears_the_dirty_flag(request):
    """TASK-31252 + TASK-32941: Discard leaves, and the rail marker and
    inspector row stop saying 'unsaved' on the next visit."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-theme")
        screen = _active_destination_screen(host)
        await _dirty_theme_editor(screen, pilot)

        await _leave_theme_and_choose(screen, pilot, "#settings-theme-leave-discard")
        assert screen.active_category == SettingsCategoryId.APPEARANCE.value
        assert screen.theme_editor_modified is False

        screen._select_category(SettingsCategoryId.THEME.value)
        await _wait_for_selector(screen, pilot, "#settings-theme-picker", timeout=8.0)
        for _ in range(6):
            await pilot.pause()
        note = screen.query_one("#settings-theme-unsaved-note", Static)
        assert "No" in str(note.renderable)


@pytest.mark.asyncio
@private_profile_test
async def test_theme_leave_with_unsaved_edits_save_writes_then_leaves(request):
    """TASK-32941: Save stores the theme file, then leaves the category."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-theme")
        screen = _active_destination_screen(host)
        editor = await _dirty_theme_editor(screen, pilot)
        name_input = editor.query_one("#settings-theme-name", Input)
        name_input.disabled = False
        name_input.value = "leave_saved"
        await pilot.pause()
        saved_path = editor.custom_themes_path / "leave_saved.toml"

        await _leave_theme_and_choose(screen, pilot, "#settings-theme-leave-save")
        assert saved_path.exists()
        assert "#123456" in saved_path.read_text(encoding="utf-8")
        assert screen.active_category == SettingsCategoryId.APPEARANCE.value
        assert screen.theme_editor_modified is False


def test_display_path_abbreviates_home_and_leaves_other_paths_alone(tmp_path):
    """TASK-31279: the inspector's themes directory reads '~/...', not a
    five-line absolute path; paths outside home are untouched."""
    import os
    from pathlib import Path

    from tldw_chatbook.UI.Screens.settings_screen import _display_path

    inside = Path.home() / ".config" / "tldw_cli" / "themes"
    assert _display_path(inside) == "~" + os.sep + os.sep.join(
        (".config", "tldw_cli", "themes")
    )
    assert _display_path(tmp_path) == str(tmp_path) or _display_path(
        tmp_path
    ).startswith("~")
