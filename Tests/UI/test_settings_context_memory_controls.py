from __future__ import annotations

import asyncio
import re
import threading
from copy import deepcopy
from html import unescape
from pathlib import Path
from unittest.mock import patch

import pytest
from textual.widgets import Button, Checkbox, Input, Select, Static

import tldw_chatbook
import tldw_chatbook.UI.Screens.settings_screen as settings_screen_module
from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
    _wait_for_selector,
    _wait_for_visible_text,
)
from Tests.UI.test_settings_provider_keyboard_journeys import _settle
from Tests.UI.test_settings_speech_tts_panel import _StyledDestinationHarness
from tldw_chatbook.Chat import provider_setup_persistence as provider_persistence_module
from tldw_chatbook.config import ConfigMutationResult
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.UI.Screens.settings_context_memory import (
    COMPACTION_MODEL_THRESHOLDS_NOTE_COPY,
    load_context_memory_values,
    load_show_model_thinking,
    load_thinking_history_policy_default,
    model_context_window_save_entry,
    model_context_window_state,
    normalize_context_memory_values,
    resolve_model_context_window,
)
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.Utils.token_counter import get_table_model_token_limit

#: How long a gated test waits for the pane a category select composes, or
#: for a save's result (a timeout costs nothing on a green run).
_PANE_TIMEOUT = 30.0


class StyledSettingsDestinationHarness(DestinationHarness):
    """Settings harness using the same bundled stylesheet as the app."""

    CSS_PATH = str(
        Path(tldw_chatbook.__file__).parent / "css" / "tldw_cli_modular.tcss"
    )


def _context_values(**updates: object) -> dict[str, object]:
    values = load_context_memory_values({}).to_mapping()
    values.update(updates)
    return values


def _static_text(widget: Static) -> str:
    renderable = widget.renderable
    return getattr(renderable, "plain", str(renderable))


def _painted_text(svg: str) -> str:
    """Return only glyphs painted into an exported Textual frame."""
    joined = "".join(re.findall(r"<text[^>]*>([^<]*)</text>", svg))
    return unescape(joined).replace("\xa0", " ")


def _capture_provider_atomic_writes(monkeypatch):
    calls: list[tuple[dict[str, object], dict[str, tuple[str, ...]]]] = []

    def writer(section_values, *, delete_keys=None):
        calls.append((deepcopy(section_values), deepcopy(delete_keys or {})))
        return ConfigMutationResult(True, True, None)

    monkeypatch.setattr(
        provider_persistence_module,
        "apply_settings_mutation_to_cli_config",
        writer,
    )
    return calls


@pytest.mark.asyncio
@private_profile_test
async def test_thinking_visibility_label_is_fully_painted_at_100_columns(
    request,
) -> None:
    """The responsive Settings workbench must preserve the toggle's state copy."""
    app = _build_test_app()
    app.app_config = {"console": {"show_model_thinking": True}}
    host = _StyledDestinationHarness(app, "settings")

    async with host.run_test(size=(100, 30)) as pilot:
        await pilot.app.workers.wait_for_complete()
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
        await pilot.pause()

        screen.query_one("#settings-console-show-model-thinking", Checkbox).focus()
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        painted = _painted_text(host.export_screenshot(simplify=True))
        assert screen._workbench_compact is True
        assert "Show model thinking (On)" in painted


@pytest.mark.asyncio
@private_profile_test
async def test_console_behavior_renders_per_model_thresholds_note_with_map(
    request,
) -> None:
    """TASK-38575: the live Settings preview shows the note only with a map."""
    app = _build_test_app()
    app.app_config = {
        "console": {
            "compaction_model_thresholds": {
                "gpt-5.2": {"trigger_ratio": 0.9, "target_ratio": 0.6}
            }
        }
    }
    host = _StyledDestinationHarness(app, "settings")

    async with host.run_test(size=(100, 30)) as pilot:
        await pilot.app.workers.wait_for_complete()
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
        await pilot.pause()

        note = screen.query_one(
            "#settings-console-context-model-thresholds-note", Static
        )
        assert str(note.renderable) == COMPACTION_MODEL_THRESHOLDS_NOTE_COPY


@pytest.mark.asyncio
@private_profile_test
async def test_console_behavior_renders_no_per_model_thresholds_note_without_map(
    request,
) -> None:
    """TASK-38575: no threshold map in config, no note row in the preview."""
    app = _build_test_app()
    app.app_config = {"console": {}}
    host = _StyledDestinationHarness(app, "settings")

    async with host.run_test(size=(100, 30)) as pilot:
        await pilot.app.workers.wait_for_complete()
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
        await pilot.pause()

        assert (
            len(screen.query("#settings-console-context-model-thresholds-note")) == 0
        )


@pytest.mark.parametrize(
    ("console_config", "expected"),
    [
        ({}, True),
        ({"show_model_thinking": False}, False),
        ({"show_model_thinking": "invalid"}, True),
    ],
)
def test_model_thinking_visibility_defaults_on_and_fails_safe(
    console_config: dict[str, object], expected: bool
) -> None:
    assert load_show_model_thinking(console_config) is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "auto"),
        ("required", "auto"),
        ("auto", "auto"),
        ("include", "include"),
        ("exclude", "exclude"),
    ],
)
def test_thinking_history_default_normalizes_only_optional_values(
    raw: object, expected: str
) -> None:
    assert (
        load_thinking_history_policy_default(
            {} if raw is None else {"thinking_history_policy_default": raw}
        )
        == expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    [
        ConfigMutationResult(False, False, "before_replace"),
        ConfigMutationResult(
            False, False, None, conflict=True, conflict_reason="identity_changed"
        ),
    ],
    ids=["before-replace", "conflict"],
)
@private_profile_test
async def test_show_model_thinking_is_canonical_immediate_and_rolls_back(
    request,
    monkeypatch,
    mutation: ConfigMutationResult,
) -> None:
    app = _build_test_app()
    app.app_config = {"console": {"show_model_thinking": False}}
    entered, release = threading.Event(), threading.Event()
    captured, refreshes = [], []

    def writer(payload):
        captured.append(payload)
        entered.set()
        assert release.wait(15)
        return mutation

    monkeypatch.setattr(
        settings_screen_module, "apply_settings_mutation_to_cli_config", writer
    )
    monkeypatch.setattr(
        SettingsScreen,
        "_signal_console_appearance_refresh",
        lambda _screen: refreshes.append(1),
    )
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(110, 40)) as pilot:
        await _settle(host, pilot)
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
        await pilot.pause()
        toggle = screen.query_one("#settings-console-show-model-thinking", Checkbox)
        assert toggle.value is False
        assert str(toggle.label) == "Show model thinking (Off)"
        try:
            toggle.value = True
            await pilot.pause()
            assert await asyncio.to_thread(entered.wait, 3)
            assert app.app_config["console"]["show_model_thinking"] is True
            assert str(toggle.label) == "Show model thinking (On)"
            assert captured == [{"console": {"show_model_thinking": True}}]
            assert len(refreshes) == 1
        finally:
            release.set()
        await _settle(host, pilot)
        assert app.app_config["console"]["show_model_thinking"] is False
        assert toggle.value is False
        assert str(toggle.label) == "Show model thinking (Off)"
        assert len(refreshes) == 2
        assert "prior setting was restored" in _static_text(
            screen.query_one("#settings-console-behavior-result", Static)
        )


@pytest.mark.asyncio
@private_profile_test
async def test_thinking_visibility_successful_noop_confirms_optimistic_value(
    request, monkeypatch
) -> None:
    """A successful structured no-op must not roll back the optimistic choice."""
    app = _build_test_app()
    app.app_config = {"console": {"show_model_thinking": False}}
    monkeypatch.setattr(
        settings_screen_module,
        "apply_settings_mutation_to_cli_config",
        lambda _payload: ConfigMutationResult(False, False, None),
    )
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(110, 40)) as pilot:
        await _settle(host, pilot)
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
        await pilot.pause()
        toggle = screen.query_one("#settings-console-show-model-thinking", Checkbox)
        toggle.value = True
        await _settle(host, pilot)
        assert app.app_config["console"]["show_model_thinking"] is True
        assert toggle.value is True
        assert (
            "visibility saved"
            in _static_text(
                screen.query_one("#settings-console-behavior-result", Static)
            ).lower()
        )


@pytest.mark.asyncio
@private_profile_test
async def test_thinking_visibility_write_drain_coalesces_and_rolls_back_latest_failure(
    request, monkeypatch
) -> None:
    """Old success cannot replace a pending choice; latest failure restores disk."""
    app = _build_test_app()
    app.app_config = {"console": {"show_model_thinking": False}}
    entered, release = threading.Event(), threading.Event()
    second_entered, release_second = threading.Event(), threading.Event()
    writes, refreshes = [], []

    def writer(payload):
        writes.append(payload["console"]["show_model_thinking"])
        if len(writes) == 1:
            entered.set()
            assert release.wait(15)
            return ConfigMutationResult(True, False, "cache_reload")
        second_entered.set()
        assert release_second.wait(15)
        return ConfigMutationResult(False, False, "before_replace")

    monkeypatch.setattr(
        settings_screen_module, "apply_settings_mutation_to_cli_config", writer
    )
    monkeypatch.setattr(
        SettingsScreen,
        "_signal_console_appearance_refresh",
        lambda _screen: refreshes.append(1),
    )
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(110, 40)) as pilot:
        await _settle(host, pilot)
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
        await pilot.pause()
        toggle = screen.query_one("#settings-console-show-model-thinking", Checkbox)
        try:
            toggle.value = True
            await pilot.pause()
            assert await asyncio.to_thread(entered.wait, 3)
            toggle.value = False
            await pilot.pause()
            assert writes == [True]
            assert app.app_config["console"]["show_model_thinking"] is False
            release.set()
            assert await asyncio.to_thread(second_entered.wait, 3)
            assert writes == [True, False]
            assert app.app_config["console"]["show_model_thinking"] is False
            assert "visibility saved" not in screen._console_behavior_result.lower()
        finally:
            release.set()
            release_second.set()
        await _settle(host, pilot)
        assert app.app_config["console"]["show_model_thinking"] is True
        assert toggle.value is True
        assert str(toggle.label) == "Show model thinking (On)"
        assert len(refreshes) == 3
        assert "prior setting was restored" in screen._console_behavior_result
        # A delayed receipt from the older choice cannot replace failure feedback.
        state = screen._console_toggle_writes["model-thinking"]
        screen._finish_console_toggle(
            "model-thinking",
            state,
            1,
            ConfigMutationResult(True, False, "cache_reload"),
            True,
        )
        assert "prior setting was restored" in screen._console_behavior_result
        assert writes == [True, False]


@pytest.mark.asyncio
@private_profile_test
async def test_thinking_visibility_overlapping_failure_matches_restart_value(
    request, monkeypatch
) -> None:
    """A failed latest write leaves the confirmed persistence and live value aligned."""
    app = _build_test_app()
    app.app_config = {"console": {"show_model_thinking": False}}
    first_started, release_first = threading.Event(), threading.Event()
    writes: list[bool] = []
    persisted = {"show_model_thinking": False}

    def fake_mutation(sections) -> ConfigMutationResult:
        value = bool(sections["console"]["show_model_thinking"])
        writes.append(value)
        if len(writes) == 1:
            first_started.set()
            assert release_first.wait(15)
            persisted["show_model_thinking"] = value
            return ConfigMutationResult(True, True, None)
        return ConfigMutationResult(False, False, "before_replace")

    monkeypatch.setattr(
        settings_screen_module, "apply_settings_mutation_to_cli_config", fake_mutation
    )
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(110, 40)) as pilot:
        await _settle(host, pilot)
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
        await pilot.pause()
        toggle = screen.query_one("#settings-console-show-model-thinking", Checkbox)
        try:
            toggle.value = True
            await pilot.pause()
            assert await asyncio.to_thread(first_started.wait, 3)
            toggle.value = False
            await pilot.pause()
            assert writes == [True]
        finally:
            release_first.set()
        await _settle(host, pilot)
        assert writes == [True, False]
        assert persisted["show_model_thinking"] is True
        assert app.app_config["console"]["show_model_thinking"] is True
        assert toggle.value is True
        assert load_show_model_thinking(persisted) is True


def test_context_memory_defaults_and_saved_overrides_share_policy_contract() -> None:
    defaults = load_context_memory_values({})
    assert defaults.conversation_budget_mode == "automatic"
    assert defaults.compaction_mode == "automatic"
    assert defaults.compaction_trigger_ratio == 0.80
    assert defaults.compaction_target_ratio == 0.55

    saved = load_context_memory_values(
        {
            "conversation_budget_mode": "custom",
            "conversation_budget_tokens": 64000,
            "compaction_mode": "automatic",
            "compaction_trigger_ratio": 0.85,
            "compaction_target_ratio": 0.60,
            "compaction_summary_max_tokens": 2048,
            "compaction_failure_behavior": "omit_older_context",
            "compaction_carry_forward_mode": "memory_with_latest_exchange",
        }
    )
    assert saved.conversation_budget_tokens == 64000
    assert saved.compaction_mode == "automatic"
    assert saved.compaction_carry_forward_mode == "memory_with_latest_exchange"


def test_context_memory_preview_notes_per_model_thresholds_only_when_mapped() -> None:
    """TASK-38575: the preview's honesty note rides the map's presence only."""
    with_map = load_context_memory_values(
        {
            "compaction_model_thresholds": {
                "gpt-5.2": {"trigger_ratio": 0.9, "target_ratio": 0.6}
            }
        }
    )
    assert with_map.model_thresholds_note == COMPACTION_MODEL_THRESHOLDS_NOTE_COPY
    assert (
        "model_thresholds_note" not in with_map.to_mapping()
    ), "the note must never stage as a form value"
    assert load_context_memory_values({}).model_thresholds_note == ""
    assert (
        load_context_memory_values(
            {
                "compaction_model_thresholds": {
                    "bad-model": {"trigger_ratio": 0.3, "target_ratio": 0.5}
                }
            }
        ).model_thresholds_note
        == ""
    ), "an all-invalid map parses empty, so no note"


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        (
            {"conversation_budget_mode": "custom", "conversation_budget_tokens": ""},
            "requires a positive token value",
        ),
        (
            {"compaction_trigger_ratio": 0.80, "compaction_target_ratio": 0.70},
            "at least 15 percentage points",
        ),
        (
            {"compaction_trigger_ratio": 0.96},
            "no greater than 95%",
        ),
    ],
)
def test_context_memory_validation_rejects_unsafe_combinations(
    updates: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        normalize_context_memory_values(_context_values(**updates))


def test_model_context_window_uses_known_tier_without_presenting_unknown_fallback() -> (
    None
):
    assert get_table_model_token_limit("gpt-4o", "openai") == 128000
    assert resolve_model_context_window({}, "openai", "gpt-4o") == 128000
    assert resolve_model_context_window({}, "openai", "unlisted-model") is None


def test_model_context_window_save_entry_preserves_effective_capabilities() -> None:
    entry = model_context_window_save_entry({}, "openai", "gpt-4o", 256000)
    assert entry["context_window"] == 256000
    assert entry["vision"] is True


def test_model_context_window_state_distinguishes_detection_from_override() -> None:
    detected = model_context_window_state({}, "openai", "gpt-4o")
    assert detected.effective_tokens == 128000
    assert detected.detected_tokens == 128000
    assert detected.configured_override_tokens is None

    configured = model_context_window_state(
        {
            "model_capabilities": {
                "models": {
                    "gpt-4o": {
                        "vision": True,
                        "context_window": 256000,
                    }
                }
            }
        },
        "openai",
        "gpt-4o",
    )
    assert configured.effective_tokens == 256000
    assert configured.detected_tokens == 128000
    assert configured.configured_override_tokens == 256000


@pytest.mark.parametrize(
    ("provider", "model", "detected", "assumed"),
    [
        # A catalog/table answer is known: Settings detects it.
        ("openai", "gpt-4o", 128000, None),
        # ADR-052's application fallback is a guess (TASK-33007 #12): the
        # Console budgets with 32,000, so Settings names it as assumed.
        ("openai", "gpt-5.6-terra", None, 32000),
        # The provider fallbacks Settings used to ignore, direct and through
        # OpenRouter's upstream.
        ("anthropic", "claude-unlisted-9", None, 200000),
        ("openrouter", "anthropic/claude-unlisted-9", None, 200000),
    ],
)
def test_settings_context_window_reads_the_shared_resolver(
    provider, model, detected, assumed
) -> None:
    """TASK-33007 #12: Settings and Chat settings answer from one resolver.

    Settings' detected window is the shared resolver's verified answer and
    its assumed window is the resolver's fallback, never staged as a value.
    """
    from tldw_chatbook.model_capabilities import ModelCapabilities
    from tldw_chatbook.Utils.token_counter import resolve_context_window

    shared = resolve_context_window(provider, model, capabilities=ModelCapabilities({}))
    state = model_context_window_state({}, provider, model)

    assert shared.tokens == (detected or assumed)
    assert shared.verified is (detected is not None)
    assert (
        state.effective_tokens,
        state.detected_tokens,
        state.assumed_tokens,
    ) == (detected, detected, assumed)


@pytest.mark.asyncio
@private_profile_test
async def test_console_memory_controls_mount_stage_and_fit_narrow_settings(
    request,
) -> None:
    app = _build_test_app()
    host = StyledSettingsDestinationHarness(app, "settings")
    async with host.run_test(size=(80, 34)) as pilot:
        await pilot.app.workers.wait_for_complete()
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
        # The pane the select composes, then the focus the jump moves: a
        # single pause was not always enough under load (gated in the UI lane).
        await _wait_for_selector(
            screen,
            pilot,
            "#settings-console-context-memory-jump",
            timeout=_PANE_TIMEOUT,
        )

        jump = screen.query_one("#settings-console-context-memory-jump", Button)
        assert "Conversation context and memory" in str(jump.label)
        jump.press()
        await _wait_for_selector(
            screen,
            pilot,
            "#settings-console-context-budget-mode:focus",
            timeout=_PANE_TIMEOUT,
        )
        budget_mode = screen.query_one("#settings-console-context-budget-mode", Select)
        assert screen.focused is budget_mode

        conversation_max = screen.query_one(
            "#settings-console-context-budget-tokens",
            Input,
        )
        conversation_label = conversation_max.parent.query_one(
            ".settings-input-label",
            Static,
        )
        response_max = screen.query_one("#settings-console-default-max-tokens", Input)
        response_label = response_max.parent.query_one(
            ".settings-input-label",
            Static,
        )
        assert _static_text(conversation_label) == "Conversation max tokens"
        assert _static_text(response_label) == "Max tokens"  # TASK-33002.1

        trigger = screen.query_one("#settings-console-context-trigger-percent", Input)
        mode = screen.query_one("#settings-console-context-compaction-mode", Select)
        representation = screen.query_one(
            "#settings-console-context-compaction-representation", Select
        )
        assert (
            _static_text(trigger.parent.query_one(".settings-input-label", Static))
            == "Compact at (%)"
        )
        assert (
            _static_text(mode.parent.query_one(".settings-input-label", Static))
            == "When limit nears"
        )
        assert (
            _static_text(
                representation.parent.query_one(".settings-input-label", Static)
            )
            == "Representation"
        )
        advanced_labels = {
            "#settings-console-context-target-percent": "Reduce context to (%)",
            "#settings-console-context-summary-max-tokens": "Summary response max",
            "#settings-console-context-failure-behavior": "If compaction fails",
            "#settings-console-context-carry-forward-mode": "Keep after compaction",
        }
        for selector, expected in advanced_labels.items():
            control = screen.query_one(selector)
            assert (
                _static_text(control.parent.query_one(".settings-input-label", Static))
                == expected
            )
        trigger.value = "85"
        # Pin a non-default choice: staging the (new) default "automatic"
        # produces no sparse-override diff against the inherited value.
        mode.value = "ask"
        representation.value = "hybrid"
        await pilot.pause()

        draft = screen._settings_drafts[SettingsCategoryId.CONSOLE_BEHAVIOR]
        assert draft.values["compaction_trigger_ratio"] == 0.85
        assert draft.values["compaction_mode"] == "ask"
        assert draft.values["compaction_representation"] == "hybrid"
        safety = screen.query_one("#settings-console-context-safety-copy", Static)
        assert "extra model call" in _static_text(safety)
        assert "remain stored" in _static_text(safety)
        assert safety.region.x + safety.region.width <= screen.region.width


@pytest.mark.asyncio
@private_profile_test
async def test_console_memory_save_blocks_invalid_trigger_target_pair(request) -> None:
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(110, 40)) as pilot:
        await pilot.app.workers.wait_for_complete()
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
        await _wait_for_selector(
            screen, pilot, "#settings-console-behavior-result", timeout=_PANE_TIMEOUT
        )

        screen._stage_console_default_value("compaction_trigger_ratio", 0.80)
        screen._stage_console_default_value("compaction_target_ratio", 0.70)
        screen.action_settings_save_category(allow_text_entry_focus=True)
        await _wait_for_visible_text(
            screen, pilot, "at least 15 percentage points", timeout=_PANE_TIMEOUT
        )

        result = screen.query_one("#settings-console-behavior-result", Static)
        assert "at least 15 percentage points" in _static_text(result)


@pytest.mark.asyncio
@private_profile_test
async def test_console_memory_save_routes_normalized_values_to_console_section(
    request,
) -> None:
    app = _build_test_app()
    captured: list[tuple[dict[str, object], dict[str, object], bool]] = []

    def _capture_save(
        _screen,
        console_values,
        chat_default_values,
        workbench_scope_fallback=False,
        agents_values=None,
        submitted=None,
    ) -> None:
        captured.append(
            (
                dict(console_values),
                dict(chat_default_values),
                bool(workbench_scope_fallback),
            )
        )

    host = DestinationHarness(app, "settings")
    with patch.object(
        SettingsScreen,
        "_settings_save_console_behavior_worker",
        new=_capture_save,
    ):
        async with host.run_test(size=(110, 40)) as pilot:
            await pilot.app.workers.wait_for_complete()
            screen = _active_destination_screen(host)
            screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
            await _wait_for_selector(
                screen,
                pilot,
                "#settings-console-context-budget-mode",
                timeout=_PANE_TIMEOUT,
            )

            screen.query_one(
                "#settings-console-context-budget-mode", Select
            ).value = "custom"
            screen.query_one(
                "#settings-console-context-budget-tokens", Input
            ).value = "64000"
            screen.query_one(
                "#settings-console-context-compaction-mode", Select
            ).value = "ask"
            screen.query_one(
                "#settings-console-context-compaction-representation", Select
            ).value = "visual_transcript"
            await pilot.pause()
            screen.action_settings_save_category(allow_text_entry_focus=True)

    assert len(captured) == 1
    console_values, chat_defaults, _fallback = captured[0]
    assert console_values["conversation_budget_mode"] == "custom"
    assert console_values["conversation_budget_tokens"] == 64000
    assert console_values["compaction_mode"] == "ask"
    assert console_values["compaction_representation"] == "visual_transcript"
    assert chat_defaults == {}


@pytest.mark.asyncio
@private_profile_test
async def test_summary_prompt_route_focuses_existing_internal_prompt_editor(
    request,
) -> None:
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(110, 40)) as pilot:
        await pilot.app.workers.wait_for_complete()
        screen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.CONSOLE_BEHAVIOR.value)
        await pilot.pause()

        screen.query_one(
            "#settings-console-context-edit-summary-prompt", Button
        ).press()
        await pilot.pause()
        await pilot.pause()

        assert screen.active_category == SettingsCategoryId.INTERNAL_PROMPTS.value
        search = screen.query_one("#internal-prompts-search", Input)
        assert search.value == "console.rewind_summarize"
        focused = screen.focused
        assert focused is not None
        assert focused.id == "prompt-row-console__rewind_summarize"


@pytest.mark.asyncio
async def test_provider_context_window_repair_saves_to_model_capability_authority(
    monkeypatch,
) -> None:
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {"provider": "OpenAI", "model": "gpt-4o"},
        "api_settings": {
            "openai": {
                "api_base_url": "https://proxy.example.test/v1",
                "api_key_env_var": "OPENAI_TEST_KEY",
                "model": "gpt-4o",
            }
        },
        "provider_setup": {"confirmed": {"openai": True, "custom": True}},
        "model_capabilities": {},
    }
    connection_before = deepcopy(
        {
            key: app.app_config[key]
            for key in ("chat_defaults", "api_settings", "provider_setup")
        }
    )
    atomic_calls = _capture_provider_atomic_writes(monkeypatch)

    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(110, 40)) as pilot:
        await pilot.app.workers.wait_for_complete()
        screen: SettingsScreen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.PROVIDERS_MODELS.value)
        await pilot.pause()

        context_input = screen.query_one("#settings-model-context-window", Input)
        assert context_input.value == "128000"
        context_input.value = "256000"
        await pilot.pause()
        screen.action_settings_save_category(allow_text_entry_focus=True)
        await pilot.pause()

    assert len(atomic_calls) == 1
    sections, deletes = atomic_calls[0]
    assert set(sections) == {"model_capabilities.models"}
    assert deletes == {}
    saved_entry = sections["model_capabilities.models"]["gpt-4o"]
    assert saved_entry["context_window"] == 256000
    assert saved_entry["vision"] is True
    assert app.app_config["model_capabilities"]["models"]["gpt-4o"] == saved_entry
    assert {
        key: app.app_config[key]
        for key in ("chat_defaults", "api_settings", "provider_setup")
    } == connection_before


@pytest.mark.asyncio
async def test_provider_context_window_reset_preserves_other_capabilities(
    monkeypatch,
) -> None:
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {"provider": "OpenAI", "model": "gpt-4o"},
        "api_settings": {
            "openai": {
                "api_base_url": "https://proxy.example.test/v1",
                "api_key_env_var": "OPENAI_TEST_KEY",
                "model": "gpt-4o",
            }
        },
        "provider_setup": {"confirmed": {"openai": True, "custom": True}},
        "model_capabilities": {
            "models": {
                "gpt-4o": {
                    "vision": True,
                    "max_images": 10,
                    "context_window": 256000,
                }
            }
        },
    }
    connection_before = deepcopy(
        {
            key: app.app_config[key]
            for key in ("chat_defaults", "api_settings", "provider_setup")
        }
    )
    atomic_calls = _capture_provider_atomic_writes(monkeypatch)

    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(110, 40)) as pilot:
        await pilot.app.workers.wait_for_complete()
        screen: SettingsScreen = _active_destination_screen(host)
        screen._select_category(SettingsCategoryId.PROVIDERS_MODELS.value)
        await pilot.pause()

        context_input = screen.query_one("#settings-model-context-window", Input)
        status = screen.query_one("#settings-model-context-window-status", Static)
        source = screen.query_one("#settings-model-context-window-source", Static)
        reset = screen.query_one("#settings-model-context-window-reset", Button)
        assert context_input.value == "256000"
        # Captures review note 11, rewritten on purpose: the row's Source
        # word and one-line help replace the "Configured override" sentence.
        assert _static_text(source) == "saved in config"
        assert _static_text(status) == "override · detected 128,000"
        assert reset.disabled is False and reset.display

        reset.press()
        await pilot.pause()
        assert context_input.value == "128000"
        assert _static_text(source) == "edited *"
        assert _static_text(status) == "detected 128,000"
        screen.action_settings_save_category(allow_text_entry_focus=True)
        await pilot.pause()

    assert atomic_calls == [
        (
            {
                "model_capabilities.models": {
                    "gpt-4o": {"vision": True, "max_images": 10}
                }
            },
            {},
        )
    ]
    assert app.app_config["model_capabilities"]["models"]["gpt-4o"] == {
        "vision": True,
        "max_images": 10,
    }
    assert {
        key: app.app_config[key]
        for key in ("chat_defaults", "api_settings", "provider_setup")
    } == connection_before
