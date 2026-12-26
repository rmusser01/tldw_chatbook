"""Targeted UI tests for the 4 Cloud Orchestrator + Local Sub-Agent UX fixes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from textual.app import ComposeResult
from textual.widgets import Button, Static

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app, attach_chachanotes_db
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.test_console_switch_model_entry_points import _switcher_ready, _until
from Tests.UI.test_console_switch_model_keys import _Harness, _drain
from Tests.UI.test_destination_shells import _wait_for_selector
from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkLimits
from tldw_chatbook.UI.Screens.acp_screen import ACPScreen
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Screens.settings_tools_hub import ToolsHubPanel
from tldw_chatbook.UI.Screens.workflows_screen import WorkflowsScreen
from tldw_chatbook.UI.Settings_Modules.settings_config_adapter import (
    SettingsConfigAdapter,
)
from tldw_chatbook.Widgets.Console.console_setup_modal import (
    CONSOLE_SETUP_MODAL_SWITCH_READY_ACTION_ID,
    ConsoleSetupModal,
)
from tldw_chatbook.Widgets.Console.console_workflow_setup import ConsoleWorkflowSetup

_ANTHROPIC_KEY = "sk-ant-" + "a" * 40


def _static_text(widget: Static) -> str:
    content = getattr(widget, "content", None)
    if content is not None:
        return str(content)
    return str(widget.render())


@pytest.mark.asyncio
@private_profile_test
async def test_setup_modal_offers_ready_provider_switch_and_alt_m_when_another_provider_is_ready(
    monkeypatch, request
) -> None:
    """Issue 1: configured Anthropic behind unconfigured OpenAI default offers Switch + Alt+M."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert SettingsConfigAdapter().save_sections(
        {
            "chat_defaults": {"provider": "openai", "model": "gpt-4.1"},
            "api_settings.openai": {"api_key": ""},
            "api_settings.anthropic": {
                "api_key": _ANTHROPIC_KEY,
                "model": "claude-sonnet-4",
            },
        }
    )
    app = _build_test_app()
    attach_chachanotes_db(app)
    app.providers_models = {
        "openai": ["gpt-4.1"],
        "anthropic": ["claude-sonnet-4"],
    }
    harness = _Harness(app)
    async with harness.run_test(size=(140, 42)) as pilot:
        console = harness.screen
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-setup-modal")
        modal = console.query_one("#console-setup-modal", ConsoleSetupModal)
        await _until(pilot, lambda: modal.is_blocking, "blocking setup modal")

        switch_btn = modal.query_one(
            f"#{CONSOLE_SETUP_MODAL_SWITCH_READY_ACTION_ID}", Button
        )
        await _until(
            pilot,
            lambda: switch_btn.display and harness.focused is switch_btn,
            "Switch to ready provider button focused",
        )
        assert "Anthropic" in str(switch_btn.label)
        assert "Alt+M" in str(switch_btn.label)
        # NN/g UX polish: Switch button sits visually above Set up provider,
        # and Step 1 + subtitle name the ready provider inline.
        setup_btn = modal.query_one("#console-setup-modal-action", Button)
        assert switch_btn.region.y < setup_btn.region.y
        step_one = _static_text(modal.query_one("#console-setup-step-1", Static))
        subtitle = _static_text(modal.query_one("#console-setup-modal-subtitle", Static))
        assert "Ready now: Anthropic" in step_one
        assert "Ready now: Anthropic" in subtitle

        # Pressing Alt+M directly from the blocking setup card opens Switch model.
        await pilot.press("alt+m")
        switcher = await _switcher_ready(harness, pilot)
        await pilot.press("escape")
        await _until(pilot, lambda: harness.screen is console, "return to console")

        # Pressing Enter on the focused Switch button opens Switch model and unlocks Console.
        await pilot.press("enter")
        switcher = await _switcher_ready(harness, pilot)
        assert switcher is not None
        await pilot.press("enter")
        await _until(pilot, lambda: harness.screen is console, "switcher closed")
        await _drain(app)
        await _until(pilot, lambda: not modal.is_blocking, "setup modal unlocked")


class _ToolsHubHarness(ConsolidatedCSSApp):
    def __init__(self, full_agent_enabled: bool) -> None:
        super().__init__()
        self.app_instance = SimpleNamespace(
            unified_mcp_service=None,
            app_config={"tools": {"full_agent_tools_enabled": full_agent_enabled}},
        )

    def compose(self) -> ComposeResult:
        yield ToolsHubPanel(self.app_instance, id="settings-tools-hub")


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    ("enabled", "expected_state"),
    [(False, "Full agent tools: Off"), (True, "Full agent tools: On")],
)
async def test_tools_hub_purpose_copy_surfaces_full_agent_tools_gate(
    enabled: bool, expected_state: str
) -> None:
    """Issue 2: Tools & MCP landing copy reports live Full agent tools Off/On state."""
    host = _ToolsHubHarness(full_agent_enabled=enabled)
    async with host.run_test(size=(140, 40)):
        purpose = host.query_one("#tools-hub-purpose", Static)
        text = _static_text(purpose)
        assert expected_state in text
        assert "Servers ▸ built-in ▸ Tool gates" in text
        assert "most people never need to change anything here." not in text
        assert "Settings ▸ Agents" in str(purpose.tooltip or "")


class _DestinationScreenHarness(ConsolidatedCSSApp):
    def __init__(self, screen) -> None:
        super().__init__()
        self._target_screen = screen

    async def on_mount(self) -> None:
        await self.push_screen(self._target_screen)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_acp_unconfigured_screen_explains_runtime_vs_llm_provider_boundary() -> None:
    """Issue 3: ACP clarifies it launches a local runtime process, not a chat LLM provider."""
    app = _build_test_app()
    screen = ACPScreen(app)
    host = _DestinationScreenHarness(screen)
    async with host.run_test(size=(140, 42)) as pilot:
        await pilot.pause()
        note = screen.query_one("#acp-provider-boundary-note", Static)
        note_text = _static_text(note)
        assert "local runtime process" in note_text
        assert "F4 Settings → Providers & Models" in note_text
        # Existing contract on #acp-empty-state remains intact.
        empty_text = _static_text(screen.query_one("#acp-empty-state", Static))
        assert "Settings" not in empty_text
        assert "Configure ACP runtime setup in ACP" in empty_text


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_workflows_screen_disambiguates_local_authoring_from_console_phased_workflows() -> None:
    """Issue 4a: Workflows screen distinguishes local authoring from Console phased workflows."""
    app = _build_test_app()
    screen = WorkflowsScreen(app)
    host = _DestinationScreenHarness(screen)
    async with host.run_test(size=(140, 42)) as pilot:
        await pilot.pause()
        hint = screen.query_one("#workflows-scope-hint", Static)
        text = _static_text(hint)
        assert "Local procedure authoring" in text
        assert "Ctrl+P → Console: New workflow…" in text


class _WorkflowSetupHarness(ConsolidatedCSSApp):
    def __init__(self, presets: tuple) -> None:
        super().__init__()
        self._presets = presets

    async def on_mount(self) -> None:
        binding = SimpleNamespace(binding_id="b1", locator="/tmp/project")
        modal = ConsoleWorkflowSetup(
            coordinator=SimpleNamespace(),
            conversation_id="conv-1",
            planner=("anthropic", "claude-sonnet-4"),
            policy=AutomaticWorkLimits(
                generations=2,
                child_launches=4,
                model_calls=12,
                budget_tokens=32000,
                output_tokens=4096,
                wall_seconds=300,
            ),
            choices=(((binding, 0),), self._presets, None),
        )
        await self.push_screen(modal)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_console_workflow_setup_shows_local_worker_tip_only_without_presets() -> None:
    """Issue 4b: Tip appears under #workflow-targets iff only @chat target exists."""
    expected_tip = (
        "Tip: add a local worker preset in F4 Settings → Agents "
        "to run tasks on a local model while this chat plans."
    )

    no_presets = _WorkflowSetupHarness(presets=())
    async with no_presets.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        tip = no_presets.screen.query_one("#workflow-targets-tip", Static)
        assert _static_text(tip) == expected_tip

    with_preset = _WorkflowSetupHarness(
        presets=(("local-coder", "ollama", "qwen2.5-coder:14b", ()),)
    )
    async with with_preset.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        assert not with_preset.screen.query("#workflow-targets-tip")


def test_onboarding_recovery_skips_base_url_required_without_endpoint_and_unkeyed_keyed_family(
    monkeypatch,
) -> None:
    """Important #6: base_url_required without endpoint & unkeyed custom endpoint on keyed family."""
    from tldw_chatbook.Chat.console_onboarding_state import (
        configured_ready_other_providers,
        env_keyed_provider_for_recovery,
    )
    from tldw_chatbook.Chat.custom_endpoint_registry import CustomEndpointEntry

    # 1. base_url_required provider (azure) with API key but no endpoint is skipped
    #    in both env-keyed and config-keyed recovery paths.
    azure_key = "az-" + "x" * 32
    config_missing_endpoint = {
        "chat_defaults": {"provider": "openai"},
        "api_settings": {
            "openai": {"api_key": ""},
            "azure": {"api_key": azure_key, "api_base_url": ""},
        },
    }
    assert (
        env_keyed_provider_for_recovery(
            config_missing_endpoint,
            "openai",
            environ={"AZURE_OPENAI_API_KEY": azure_key},
        )
        is None
    )
    assert (
        env_keyed_provider_for_recovery(
            config_missing_endpoint,
            "openai",
            environ={},
        )
        is None
    )

    # Once an endpoint is configured, azure becomes eligible for recovery.
    config_with_endpoint = {
        "chat_defaults": {"provider": "openai"},
        "api_settings": {
            "openai": {"api_key": ""},
            "azure": {
                "api_key": azure_key,
                "api_base_url": "https://example.openai.azure.com",
            },
        },
    }
    assert (
        env_keyed_provider_for_recovery(
            config_with_endpoint,
            "openai",
            environ={},
        )
        == "azure"
    )

    # 2. Unkeyed custom endpoint riding a keyed family whose family readiness is not ready
    #    is skipped by configured_ready_other_providers.
    fake_entry = CustomEndpointEntry(
        slug="keyed-ep",
        display_name="Keyed Endpoint",
        family="anthropic",
        base_url="https://api.example.com/v1",
        api_key=None,
        api_key_env=None,
    )
    monkeypatch.setattr(
        "tldw_chatbook.Chat.custom_endpoint_registry.load_custom_endpoints",
        lambda _cfg: {"keyed-ep": fake_entry},
    )
    ready_without_key = configured_ready_other_providers(
        {"api_settings": {"openai": {"api_key": ""}, "anthropic": {"api_key": ""}}},
        "openai",
        environ={},
    )
    assert all(c.provider_key != "custom-ep:keyed-ep" for c in ready_without_key)

    # When the keyed family IS ready (e.g. via env var), the endpoint qualifies.
    ready_with_family_key = configured_ready_other_providers(
        {"api_settings": {"openai": {"api_key": ""}, "anthropic": {"api_key": ""}}},
        "openai",
        environ={"ANTHROPIC_API_KEY": _ANTHROPIC_KEY},
    )
    assert any(c.provider_key == "custom-ep:keyed-ep" for c in ready_with_family_key)
