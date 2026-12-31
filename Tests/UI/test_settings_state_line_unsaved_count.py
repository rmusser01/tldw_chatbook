"""The dirty State line keeps its save-model badge and counts unsaved fields.

TASK-33002.4: with unsaved edits the State line used to drop ADR-303's
persistence badge for "State: Unsaved changes | ...", and nothing said how
much was unsaved. It now reads "State: {badge} · N unsaved | ..." where N is
the number of fields that differ from their saved values.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from textual.widgets import Button, Input, Select, Static

from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
    _static_text,
    _wait_for_selector,
)
from Tests.UI.test_settings_category_sweep import (
    _click_settings_category,
    _settle_settings,
)
from Tests.UI.test_settings_narrow_layout import _SettingsCssHarness
from tldw_chatbook import config as config_module
from tldw_chatbook.Backup_Recovery.unsaved_editors import (
    UnsavedEditor,
    probe_unsaved_editors,
)
from tldw_chatbook.config import ConfigMutationResult
from tldw_chatbook.state.settings_config_models import (
    SettingsCategoryId,
    SettingsDraft,
    SettingsValidationResult,
)
from tldw_chatbook.UI.Navigation.screen_state_store import (
    RuntimeIdentity,
    ScreenStateStore,
)
from tldw_chatbook.UI.Screens import settings_screen as settings_screen_module
from tldw_chatbook.UI.Screens.settings_network_defaults import (
    SettingsNetworkTLS,
    build_network_save_sections,
    load_network_tls,
)
from tldw_chatbook.UI.Screens.settings_screen import (
    GUIDED_SETTINGS_MUTATION_CATEGORIES,
    PROVIDER_NO_CHANGES_COPY,
    PROVIDER_SAVED_COPY,
    SettingsScreen,
)
from tldw_chatbook.UI.Settings_Modules.category_panels import (
    CATEGORY_PANELS,
    NETWORK_PANEL,
    NETWORK_TLS_MODE_OPTIONS,
)
from tldw_chatbook.UI.Settings_Modules.settings_config_adapter import (
    SettingsConfigAdapter,
)
from tldw_chatbook.UI.Settings_Modules.settings_quit_guard import (
    unsaved_settings_titles,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.UI.Speech.settings_speech_tts import load_global_speech_tts_state
from tldw_chatbook.Widgets.Settings_Widgets.speech_tts_panel_types import (
    SpeechTTSPanelDraftSnapshot,
    _RealtimeSettingsDraft,
)

_REALTIME = _RealtimeSettingsDraft(
    False,
    "openai",
    "gpt-realtime",
    "",
    "30",
    "auto",
    "semantic_vad",
    "0.5",
    "500",
    "",
    False,
)
_STAGING_CATEGORIES = (
    *sorted(GUIDED_SETTINGS_MUTATION_CATEGORIES, key=lambda c: c.value),
    SettingsCategoryId.IMAGE_GENERATION,
    SettingsCategoryId.VIDEO_GENERATION,
    SettingsCategoryId.ADVANCED_CONFIG,
    SettingsCategoryId.NETWORK,  # registered panel; review N5
)


def _speech_snapshot(**changes) -> SpeechTTSPanelDraftSnapshot:
    original = load_global_speech_tts_state({}, environment={})
    state = load_global_speech_tts_state({}, environment={})
    for provider, values in changes.pop("saved", {}).items():
        original.providers[provider].update(values)
        state.providers[provider].update(values)
    for provider, values in changes.pop("providers", {}).items():
        state.providers[provider].update(values)
    if "saved_consent" in changes:
        original.openai_plaintext_confirmation = changes["saved_consent"]
        state.openai_plaintext_confirmation = changes.pop("saved_consent")
    if "consent" in changes:
        state.openai_plaintext_confirmation = changes.pop("consent")
    if "edit" in changes:
        changes.pop("edit")(state)
    if "speed" in changes:
        state.defaults.speed = changes.pop("speed")
    return SpeechTTSPanelDraftSnapshot(
        state=state,
        original_state=original,
        realtime_draft=replace(_REALTIME, **changes),
        realtime_original=replace(_REALTIME),
        configure_provider="kokoro",
        draft_revision=1,
    )


def test_speech_snapshot_counts_fields_that_differ_from_saved() -> None:
    """Validated values compare, so text that parses to the saved value is clean."""
    assert _speech_snapshot().unsaved_field_count() == 0
    snapshot = _speech_snapshot(
        speed=1.5,
        providers={
            "kokoro": {"max_tokens": 600},
            # Collected from an Input as text; validates to the saved 0.5.
            "elevenlabs": {"stability": "0.5"},
        },
        idle_timeout_minutes="45",
    )
    assert snapshot.unsaved_field_count() == 3
    assert snapshot.has_unsaved_fields()
    # TASK-41049: the saved numbers, typed another way.
    typed = {"elevenlabs": {"stability": "0.50"}, "kokoro": {"max_tokens": " 500 "}}
    snapshot = _speech_snapshot(providers=typed)
    assert snapshot.state.providers["kokoro"] != snapshot.original_state.providers["kokoro"]
    assert snapshot.unsaved_field_count() == 0


def test_speech_snapshot_compares_what_is_shown_where_it_cannot_validate() -> None:
    """TASK-41049: a saved number out of range, shown as Input text, is no
    edit, and one field typed wrong does not make its neighbours edits."""
    saved = {"kokoro": {"max_tokens": 0}}
    shown = {"kokoro": {"max_tokens": "0"}}
    assert _speech_snapshot(saved=saved, providers=shown).unsaved_field_count() == 0
    typed = {"elevenlabs": {"stability": "abc", "similarity_boost": "0.8", "style": "0.0"}}
    assert _speech_snapshot(providers=typed).unsaved_field_count() == 1


def test_speech_consent_no_save_has_kept_is_unsaved_for_its_endpoint_only() -> None:
    from tldw_chatbook.UI.Speech.settings_speech_tts import (
        OpenAIPlaintextConfirmation,
        required_openai_plaintext_confirmation_fingerprint,
    )

    saved = {
        "openai": {
            "authentication_mode": "none",
            "base_url": "http://voice.example.test:8765/v1/audio/speech",
        }
    }
    state = _speech_snapshot(saved=saved).state
    given = OpenAIPlaintextConfirmation(
        required_openai_plaintext_confirmation_fingerprint(state)
    )
    assert not _speech_snapshot(saved=saved).has_unsaved_fields()
    assert _speech_snapshot(saved=saved, consent=given).has_unsaved_fields()
    assert not _speech_snapshot(saved=saved, saved_consent=given).has_unsaved_fields()
    other = OpenAIPlaintextConfirmation("0" * 64)
    assert not _speech_snapshot(saved=saved, consent=other).has_unsaved_fields()
    assert not _speech_snapshot(consent=given).has_unsaved_fields()  # needs none


#: State fields a user never edits: metadata the snapshot's copy drops, and the
#: flag for a saved consent no endpoint needs, which the panel answers for.
_SPEECH_STATE_NOT_EDITED = {
    "credentials",
    "defaults_source",
    "provider_sources",
    "provider_field_sources",
    "openai_plaintext_confirmation_cleanup_needed",
}


def test_every_field_of_the_speech_state_is_compared_or_no_edit() -> None:
    """TASK-41049: the backup check no longer compares the two states raw, so a
    field added to them is clean until something here says who reads it."""
    from dataclasses import fields

    from tldw_chatbook.Backup_Recovery.unsaved_editors import speech_snapshot_dirty
    from tldw_chatbook.UI.Speech.settings_speech_tts import (
        GlobalSpeechTTSState,
        OpenAIPlaintextConfirmation,
        required_openai_plaintext_confirmation_fingerprint,
    )

    saved = {
        "openai": {
            "authentication_mode": "none",
            "base_url": "http://voice.example.test:8765/v1/audio/speech",
        }
    }

    def consent(state) -> None:
        state.openai_plaintext_confirmation = OpenAIPlaintextConfirmation(
            required_openai_plaintext_confirmation_fingerprint(state)
        )

    edits = {
        "defaults": lambda state: setattr(state.defaults, "speed", 1.5),
        "providers": lambda state: state.providers["kokoro"].update(max_tokens="600"),
        "openai_plaintext_confirmation": consent,
    }
    names = {field.name for field in fields(GlobalSpeechTTSState)}
    assert names == set(edits) | _SPEECH_STATE_NOT_EDITED
    assert not speech_snapshot_dirty(_speech_snapshot(saved=saved))
    for name, edit in edits.items():
        snapshot = _speech_snapshot(saved=saved, edit=edit)
        assert getattr(snapshot.state, name) != getattr(snapshot.original_state, name)
        assert speech_snapshot_dirty(snapshot), name


def test_every_speech_default_is_compared() -> None:
    """The same for the defaults, whose validated form leaves a field out."""
    from dataclasses import fields

    from tldw_chatbook.UI.Speech.settings_speech_tts import GlobalSpeechTTSDefaults

    for field in fields(GlobalSpeechTTSDefaults):

        def edit(state, name=field.name) -> None:
            value = getattr(state.defaults, name)
            other = value + 0.25 if isinstance(value, float) else f"{value or ''}x"
            setattr(state.defaults, name, other)

        snapshot = _speech_snapshot(edit=edit)
        assert snapshot.unsaved_field_count() > 0, field.name


def test_a_draft_pair_added_to_the_speech_snapshot_later_is_compared(
    monkeypatch,
) -> None:
    from dataclasses import dataclass, fields

    from tldw_chatbook.Backup_Recovery.unsaved_editors import speech_snapshot_dirty
    from tldw_chatbook.Widgets.Settings_Widgets import speech_tts_panel_types

    @dataclass(frozen=True, slots=True, repr=False)
    class Later(SpeechTTSPanelDraftSnapshot):
        later_draft: str = "saved"
        later_original: str = "saved"

    monkeypatch.setattr(speech_tts_panel_types, "SpeechTTSPanelDraftSnapshot", Later)
    now = _speech_snapshot()
    values = {field.name: getattr(now, field.name) for field in fields(now)}
    assert not speech_snapshot_dirty(Later(**values))
    edited = Later(**values, later_draft="typed")
    assert not edited.has_unsaved_fields()  # its own answer has not heard of it
    assert speech_snapshot_dirty(edited)


@pytest.mark.asyncio
@private_profile_test
async def test_console_behavior_line_keeps_badge_and_counts_fields(request) -> None:
    screen = SettingsScreen(_build_test_app())
    category = SettingsCategoryId.CONSOLE_BEHAVIOR
    draft = SettingsDraft(category=category)
    draft.set_value("paste_collapse_threshold", 50, 503)
    draft.set_value("max_parallel_runs", 2, 3)
    screen._settings_drafts[category] = draft
    scope = "Changes affect global Console fallbacks after save."

    assert screen._category_state_banner_text(category) == (
        f"State: Draft — save with s · 2 unsaved · revert with r | {scope}"
    )
    draft.set_value("max_parallel_runs", 2, 2)  # reverted back by hand
    assert screen._category_state_banner_text(category) == (
        f"State: Draft — save with s · 1 unsaved · revert with r | {scope}"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_providers_models_counts_fields_not_draft_keys(request) -> None:
    """The context window and its reset flag are one field; snapshot
    preferences are two fields that live outside the draft."""
    screen = SettingsScreen(_build_test_app())
    category = SettingsCategoryId.PROVIDERS_MODELS
    draft = SettingsDraft(category=category)
    draft.set_value("provider", "openai", "openai")
    draft.set_value("model_context_window", "", "32768")
    draft.set_value("model_context_window_reset", False, True)
    screen._settings_drafts[category] = draft
    scope = screen._category_state_scope_text(category)

    assert screen._category_state_banner_text(category) == (
        f"State: Draft — save with s · 1 unsaved | {scope}"
    )
    draft.set_value("model_profile_temperature", "", "0.4")
    loaded = type("Loaded", (), {"enabled": True, "keep_count": 5})()
    screen._snapshot_preferences_loaded = loaded
    screen._snapshot_preferences_raw = (False, "7")
    assert screen._category_state_banner_text(category) == (
        f"State: Draft — save with s · 4 unsaved | {scope}"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_other_staging_lines_keep_their_own_badge(request) -> None:
    screen = SettingsScreen(_build_test_app())
    image = SettingsCategoryId.IMAGE_GENERATION
    draft = SettingsDraft(category=image)
    draft.set_value("default_backend", "a", "b")
    screen._settings_drafts[image] = draft
    assert screen._category_state_banner_text(image) == (
        "State: Draft — save/revert below · 1 unsaved | "
        "Defaults affect future Console image generations."
    )

    advanced = SettingsCategoryId.ADVANCED_CONFIG
    screen._category_has_unsaved_changes = lambda category: category is advanced
    assert screen._category_state_banner_text(advanced) == (
        "State: Validate, then Save · 1 unsaved | Draft kept when you leave; "
        "use raw editor controls."
    )


@pytest.mark.asyncio
@private_profile_test
async def test_invalid_draft_keeps_badge_and_count(request) -> None:
    """Final review (Task 4 ruling): "State: Needs correction | ..." dropped
    both the badge and the count on Appearance, Library & RAG and Storage."""
    screen = SettingsScreen(_build_test_app())
    problem = "Media database path must not be blank."
    invalid = SettingsValidationResult(False, problem)
    screen._appearance_validation_result = lambda: invalid
    screen._library_rag_validation_result = lambda: invalid
    screen._storage_validation_result = lambda: invalid
    for category in (
        SettingsCategoryId.APPEARANCE,
        SettingsCategoryId.LIBRARY_RAG,
        SettingsCategoryId.STORAGE,
    ):
        screen._category_has_unsaved_changes = lambda c, category=category: (
            c is category
        )
        screen._category_unsaved_count = lambda c: 2
        assert screen._category_state_banner_text(category) == (
            f"State: Draft — save with s · 2 unsaved | Needs correction: {problem}"
        ), category


@pytest.mark.asyncio
@private_profile_test
async def test_categories_without_a_draft_keep_todays_badge(request) -> None:
    """AC#4: the clean line is "State: {badge} | {scope}", as before."""
    screen = SettingsScreen(_build_test_app())
    expected = {
        SettingsCategoryId.NETWORK: "Pending — save with s",
        # TASK-36387, rewritten on purpose: the category list's own words.
        SettingsCategoryId.WORKSPACES: "Immediate actions",
        SettingsCategoryId.SPLASH_SCREEN: "Auto-saved",
        SettingsCategoryId.INTERNAL_PROMPTS: "Per-item Save/Reset",
        # Capture finding 3 (TASK-33007), rewritten on purpose: at rest a
        # draft category says it holds no changes, not "Draft".
        SettingsCategoryId.CONSOLE_BEHAVIOR: "No changes · edits save with s",
    }
    for category, badge in expected.items():
        text = screen._category_state_banner_text(category)
        assert text == f"State: {badge} | {screen._category_state_scope_text(category)}"
        assert "unsaved" not in text


@pytest.mark.asyncio
@private_profile_test
async def test_dirty_state_line_renders_without_a_new_row_at_211x44(request) -> None:
    """AC#1/AC#2 on the real banner (production stylesheet, 211x44).

    Every staging category's worst-case dirty line (99 unsaved) renders in no
    more rows than its clean line, and a real Console Behavior edit counts up
    and back down as fields are edited and reverted by hand.
    """
    host = _SettingsCssHarness(_build_test_app(), "settings")
    async with host.run_test(size=(211, 44)) as pilot:
        screen = _active_destination_screen(host)
        category = SettingsCategoryId.CONSOLE_BEHAVIOR
        screen._select_category(category.value)
        await _wait_for_selector(
            screen, pilot, "#settings-console-paste-collapse-threshold"
        )
        banner = screen.query_one("#settings-category-state-banner", Static)
        assert banner.content_region.width == 120

        async def rows(text: str) -> int:
            banner.update(text)
            await pilot.pause()
            return banner.content_region.height

        real_dirty = screen._category_has_unsaved_changes
        real_count = screen._category_unsaved_count
        for staged in _STAGING_CATEGORIES:
            clean = screen._category_state_banner_text(staged)
            screen._category_has_unsaved_changes = lambda c, staged=staged: c is staged
            screen._category_unsaved_count = lambda c: 99
            dirty = screen._category_state_banner_text(staged)
            screen._category_has_unsaved_changes = real_dirty
            screen._category_unsaved_count = real_count
            assert "· 99 unsaved" in dirty, dirty
            assert await rows(dirty) <= await rows(clean), (staged, dirty)
        banner.update(screen._category_state_banner_text(category))

        threshold = screen.query_one(
            "#settings-console-paste-collapse-threshold", Input
        )
        runs = screen.query_one("#settings-console-max-parallel-runs", Input)
        saved_threshold, saved_runs = threshold.value, runs.value
        threshold.value = str(int(saved_threshold or 0) + 7)
        await pilot.pause()
        assert "· 1 unsaved · revert with r | " in _static_text(banner)
        runs.value = str(int(saved_runs or 1) + 1)
        await pilot.pause()
        assert "· 2 unsaved · revert with r | " in _static_text(banner)
        threshold.value = saved_threshold
        await pilot.pause()
        assert "· 1 unsaved · revert with r | " in _static_text(banner)
        assert banner.content_region.height == 1
        runs.value = saved_runs
        await pilot.pause()
        assert _static_text(banner) == (
            "State: No changes · edits save with s | "
            "Changes affect global Console fallbacks after save."
        )


@pytest.mark.asyncio
@private_profile_test
async def test_image_gen_counts_a_two_key_clear_as_one_field(request) -> None:
    """TASK-33002.11: Clear on SwarmUI's token stages the token and its legacy
    api_key spelling, two draft keys for one field, and the count said 2."""
    host = _SettingsCssHarness(_build_test_app(), "settings")
    async with host.run_test(size=(211, 44)) as pilot:
        screen = _active_destination_screen(host)
        category = SettingsCategoryId.IMAGE_GENERATION
        screen._select_category(category.value)
        base_url = "#settings-imagegen-field-swarmui-base_url"
        await _wait_for_selector(screen, pilot, base_url, timeout=8.0)
        banner = screen.query_one("#settings-category-state-banner", Static)

        screen._handle_image_gen_clear("swarmui", "swarm_token")
        await pilot.pause()
        assert len(screen._settings_drafts[category].dirty_keys) == 2
        assert "· 1 unsaved | " in _static_text(banner)

        field = screen.query_one(base_url, Input)
        saved = field.value
        field.value = saved + "/edited"
        await pilot.pause()
        assert "· 2 unsaved | " in _static_text(banner)
        field.value = saved  # set back by hand
        await pilot.pause()
        assert "· 1 unsaved | " in _static_text(banner)


@pytest.mark.asyncio
@private_profile_test
async def test_video_gen_counts_an_edit_and_a_clear_of_one_field_once(request) -> None:
    """TASK-33002.11: a backend field staged as an edit and as a Clear is one
    field; a global key beside it is another."""
    screen = SettingsScreen(_build_test_app())
    video = SettingsCategoryId.VIDEO_GENERATION
    draft = SettingsDraft(category=video)
    draft.set_value("field::fal::api_key", "", "typed")
    draft.set_value("cleared::fal::api_key", False, True)
    screen._settings_drafts[video] = draft
    assert screen._category_unsaved_count(video) == 1
    draft.set_value("max_store_mb", "500", "600")
    assert screen._category_unsaved_count(video) == 2
    draft.set_value("max_store_mb", "500", "500")  # set back by hand
    assert screen._category_unsaved_count(video) == 1


@pytest.mark.asyncio
@private_profile_test
async def test_f1_help_says_switching_categories_keeps_the_draft(request) -> None:
    """TASK-33002.10: the State line dropped "switching categories keeps this
    draft" to fit the count (TASK-33002.4), and no in-app surface said it.
    F1 help says it on every category whose draft a switch keeps; Speech &
    TTS asks on leave instead, and Advanced Config's State line says it."""
    screen = SettingsScreen(_build_test_app())
    keeps = {
        *GUIDED_SETTINGS_MUTATION_CATEGORIES,
        SettingsCategoryId.IMAGE_GENERATION,
        SettingsCategoryId.VIDEO_GENERATION,
        SettingsCategoryId.NETWORK,  # TASK-1378.1: kept on switch, marked *
    } - {SettingsCategoryId.SPEECH_TTS}
    note = "Switching categories keeps the draft; the rail marks it with *."
    for category in SettingsCategoryId:
        body = screen._workbench_help_state(category).render_text()
        assert (note in body) is (category in keeps), category


# --- Network, served by its registered panel (TASK-1378.1) ---------------
# ADR-303 staged model with no SettingsDraft: an edit is unsaved (rail *,
# banner count, quit prompt), s saves it, r discards it after asking.

_NETWORK = SettingsCategoryId.NETWORK
_NETWORK_SCOPE = "Trust applies to new connections; open ones keep theirs."
_NETWORK_GUIDED = (
    "Save with s: the TLS trust setting applies to newly created clients; "
    "already-open connections keep their trust policy until restart."
)


async def _open_network(host, pilot) -> SettingsScreen:
    await _settle_settings(pilot)
    await _click_settings_category(pilot, "network")
    return _active_destination_screen(host)


def _capture_toasts(screen, monkeypatch) -> list[tuple[str, str]]:
    toasts: list[tuple[str, str]] = []

    def _notify(message, *args, severity="information", **kwargs):
        toasts.append((str(message), severity))

    monkeypatch.setattr(screen.app, "notify", _notify)
    return toasts


@pytest.mark.asyncio
@private_profile_test
async def test_registered_panels_answer_the_screens_category_questions(request) -> None:
    """For a registered category the screen asks its panel, so the two give one
    answer: unsaved state (and the quit guard), badge, both scope lines, and
    what s and r may do (from the panel's ADR-303 commit model). Leaving
    Settings keeps a panel's staged edit, so the quit prompt stays true."""
    screen = SettingsScreen(_build_test_app())
    for category, panel in CATEGORY_PANELS.items():
        scope = panel.scope_text(screen)
        assert screen._persistence_badge(category) == panel.commit_model.badge
        assert screen._guided_action_message(category) == scope.guided
        assert screen._category_state_scope_text(category) == scope.banner
        for action, allowed in (
            ("save", panel.commit_model.saves),
            ("revert", panel.commit_model.reverts),
        ):
            assert SettingsScreen._category_action_supported(category, action) is allowed
    assert screen._category_has_unsaved_changes(_NETWORK) is False
    screen._category_panel_states[_NETWORK] = {"mode": "off"}
    assert NETWORK_PANEL.has_unsaved_changes(screen) is True
    assert screen._category_has_unsaved_changes(_NETWORK) is True
    assert "Network" in unsaved_settings_titles(screen)

    revisit = SettingsScreen(_build_test_app())
    revisit.restore_state(screen.save_state())
    assert NETWORK_PANEL.pending(revisit) == {"mode": "off"}
    assert revisit._category_has_unsaved_changes(_NETWORK) is True

    # Recovery mode's unsaved-work check gives the same answer, live and kept.
    live = probe_unsaved_editors(editors=(screen,))
    assert live == (UnsavedEditor("Settings", "needs-user-save-discard"),)
    store = ScreenStateStore()
    store.save("settings", screen.save_state(), RuntimeIdentity("server", "other"))
    kept = probe_unsaved_editors(screen_state_store=store)
    assert kept == (UnsavedEditor("Retained Settings", "needs-user-save-discard"),)


@pytest.mark.asyncio
@private_profile_test
async def test_network_select_edit_marks_the_rail_banner_and_quit_prompt(
    request,
) -> None:
    """Review I2 + M4: an edit through the real Select reaches the card's
    handler, repaints the warning, marks the rail and the banner, and makes
    the quit prompt name Network; a category hop keeps it without asking."""
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_network(host, pilot)
        # The Select and Input echo their seeded values on mount: no edit.
        assert screen._category_has_unsaved_changes(_NETWORK) is False
        assert screen._persistence_badge(_NETWORK) == "Pending — save with s"
        assert screen._guided_action_message(_NETWORK) == _NETWORK_GUIDED
        assert screen._category_state_banner_text(_NETWORK) == (
            f"State: Pending — save with s | {_NETWORK_SCOPE}"
        )

        screen.query_one("#settings-network-ssl-mode", Select).value = "off"
        await pilot.pause()
        warning = screen.query_one("#settings-network-warning", Static)
        assert _static_text(warning).startswith("Verification is DISABLED")
        rail = screen.query_one("#settings-category-network", Button)
        assert str(rail.label).endswith(" *")
        banner = screen.query_one("#settings-category-state-banner", Static)
        assert _static_text(banner) == (
            "State: Pending — save with s · 1 unsaved · revert with r | "
            f"{_NETWORK_SCOPE}"
        )

        quit_flow = host.run_worker(screen.confirm_quit(), exit_on_error=False)
        await pilot.pause(0.3)
        prompt = host.screen
        assert isinstance(prompt, ConfirmationDialog)
        assert "Network" in prompt.message
        await pilot.click("#cancel-button")  # Keep editing
        await pilot.pause(0.2)
        assert await quit_flow.wait() is False

        await _click_settings_category(pilot, "appearance")
        assert screen.active_category == "appearance"  # no leave prompt
        await _click_settings_category(pilot, "network")
        assert screen.query_one("#settings-network-ssl-mode", Select).value == "off"
        assert NETWORK_PANEL.pending(screen)["mode"] == "off"


@pytest.mark.asyncio
@private_profile_test
async def test_network_s_saves_through_the_screens_config_adapter(
    request, monkeypatch
) -> None:
    """Review M5: a panel saves through the screen's adapter seam, so the
    dominant patch (``settings_screen.SettingsConfigAdapter``) reaches it."""
    saved: list[dict] = []

    class _FakeAdapter:
        def save_sections(self, sections):
            saved.append({k: dict(v) for k, v in dict(sections).items()})
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", _FakeAdapter)
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_network(host, pilot)
        screen.query_one("#settings-network-ssl-mode", Select).value = "off"
        await pilot.pause()
        rail = screen.query_one("#settings-category-network", Button)
        rail.focus()
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert saved == [build_network_save_sections(SettingsNetworkTLS("off"))]
        assert screen._category_has_unsaved_changes(_NETWORK) is False
        assert not str(rail.label).endswith(" *")


@pytest.mark.asyncio
@private_profile_test
async def test_network_rejects_missing_ca_then_saves_a_valid_one(
    request, tmp_path, monkeypatch
) -> None:
    saved: list[dict] = []

    def _capture(sections):
        saved.append({k: dict(v) for k, v in dict(sections).items()})
        return True

    monkeypatch.setattr(SettingsConfigAdapter, "save_sections", staticmethod(_capture))
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_network(host, pilot)
        toasts = _capture_toasts(screen, monkeypatch)
        NETWORK_PANEL.stage(
            screen, mode="custom-ca", ca_bundle_path=str(tmp_path / "missing.pem")
        )
        screen.action_settings_save_category()  # verified sync: -> None
        assert saved == []  # invalid path rejected, nothing written
        assert len(toasts) == 1 and toasts[0][1] == "error"
        assert NETWORK_PANEL.pending(screen)["mode"] == "custom-ca"

        toasts.clear()
        ca = tmp_path / "corp.pem"
        ca.write_text("# corp ca")
        NETWORK_PANEL.stage(screen, ca_bundle_path=str(ca))
        screen.action_settings_save_category()
        assert saved == [{"network": {"ssl_verify": str(ca)}}]
        assert toasts == [("Network TLS setting saved.", "information")]
        assert NETWORK_PANEL.pending(screen) == {}  # cleared after the save
        # qodo PR #2223 bug 5: the app's in-memory config mapping must
        # reflect the save, or the next detail render shows the stale
        # pre-save mode/path.
        assert load_network_tls(screen._app_config_mapping()).ca_bundle_path == str(ca)
        guided_text = screen.query_one("#settings-guided-action-state", Static)
        assert "Read-only" not in _static_text(guided_text)


@pytest.mark.asyncio
@private_profile_test
async def test_network_save_failure_keeps_the_edit_and_r_discards_it_after_asking(
    request, monkeypatch
) -> None:
    monkeypatch.setattr(
        SettingsConfigAdapter, "save_sections", staticmethod(lambda sections: False)
    )
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_network(host, pilot)
        toasts = _capture_toasts(screen, monkeypatch)
        screen.query_one("#settings-network-ssl-mode", Select).value = "off"
        await pilot.pause()
        screen.action_settings_save_category()
        assert toasts == [("Failed to save Network TLS setting.", "error")]
        assert screen._category_has_unsaved_changes(_NETWORK) is True

        screen.action_settings_revert_category()
        await pilot.pause(0.2)
        assert isinstance(host.screen, ConfirmationDialog)
        await pilot.click("#cancel-button")  # Keep editing
        await pilot.pause(0.2)
        assert screen._category_has_unsaved_changes(_NETWORK) is True

        toasts.clear()
        screen.action_settings_revert_category()
        await pilot.pause(0.2)
        await pilot.click("#confirm-button")  # Discard changes
        await _settle_settings(pilot)
        assert screen._category_has_unsaved_changes(_NETWORK) is False
        assert toasts == [("Settings category changes reverted.", "information")]
        select = screen.query_one("#settings-network-ssl-mode", Select)
        assert select.value == "verify"  # repainted from the loaded config


@pytest.mark.asyncio
@pytest.mark.parametrize("ssl_verify", ["moved-ca-file", 7], ids=["moved-ca-file", "not-a-mode"])
@private_profile_test
async def test_network_with_an_unreadable_ssl_verify_opens_clean_and_r_keeps_it_clean(
    request, tmp_path, ssl_verify
) -> None:
    """Review N1: an ``ssl_verify`` the loader reads as "invalid" (a CA file
    since moved away, or a value of no known form) seeded the Select with
    "verify", and the Select's mount echo was staged as an edit: opening
    Network raised a ``*`` no ``r`` could clear and blocked Recovery. Opening
    is no edit; a real choice on that Select still is, and ``r`` clears it."""
    if ssl_verify == "moved-ca-file":
        ssl_verify = str(tmp_path / "corp-ca.pem")  # configured, then moved
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        screen = _active_destination_screen(host)
        screen._app_config_update_target().update({"network": {"ssl_verify": ssl_verify}})
        await _click_settings_category(pilot, "network")
        assert screen.query_one("#settings-network-invalid-row", Static)

        def marked() -> bool:
            rail = screen.query_one("#settings-category-network", Button)
            return str(rail.label).endswith(" *")

        assert screen._category_has_unsaved_changes(_NETWORK) is False
        assert not marked()
        assert "Network" not in unsaved_settings_titles(screen)
        store = ScreenStateStore()
        store.save("settings", screen.save_state(), RuntimeIdentity("server", "other"))
        assert probe_unsaved_editors(screen_state_store=store) == ()

        screen.query_one("#settings-network-ssl-mode", Select).value = "off"
        await pilot.pause()
        assert NETWORK_PANEL.pending(screen)["mode"] == "off"
        assert screen._category_has_unsaved_changes(_NETWORK) is True and marked()

        screen.action_settings_revert_category()
        await pilot.pause(0.2)
        await pilot.click("#confirm-button")  # Discard changes
        await _settle_settings(pilot)
        assert screen._category_has_unsaved_changes(_NETWORK) is False
        assert not marked()
        screen.action_settings_revert_category()  # nothing left: no dialog
        await pilot.pause(0.2)
        assert not isinstance(host.screen, ConfirmationDialog)


@pytest.mark.asyncio
@pytest.mark.parametrize("ssl_verify", [True, 7], ids=["valid", "invalid"])
@private_profile_test
async def test_network_s_with_no_edit_writes_nothing_and_says_so(
    request, monkeypatch, ssl_verify
) -> None:
    """TASK-41050: ``s`` on an unedited Network rewrote ``[network] ssl_verify``."""
    saved: list[dict] = []

    def _capture(sections):
        saved.append(dict(sections))
        return True

    monkeypatch.setattr(SettingsConfigAdapter, "save_sections", staticmethod(_capture))
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        screen = _active_destination_screen(host)
        screen._app_config_update_target().update({"network": {"ssl_verify": ssl_verify}})
        await _click_settings_category(pilot, "network")
        toasts = _capture_toasts(screen, monkeypatch)
        screen.query_one("#settings-category-network", Button).focus()
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert saved == []
        assert toasts == [("No Settings changes to save.", "information")]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["verify", "off", "custom-ca"])
@private_profile_test
async def test_network_with_an_invalid_ssl_verify_shows_no_mode_and_one_pick_stages(
    request, mode
) -> None:
    """TASK-41050: the Select showed "Verify" for an invalid ``ssl_verify``, so
    picking Verify changed nothing. It shows its prompt instead, one pick of any
    mode is an edit, and the prompt row, being no mode, puts the pick back."""
    # A value that is also broken markup: the invalid row shows it literally.
    assert SettingsConfigAdapter().save_sections({"network": {"ssl_verify": "[/x]"}})
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_network(host, pilot)
        select = screen.query_one("#settings-network-ssl-mode", Select)
        invalid_row = screen.query_one("#settings-network-invalid-row", Static)
        assert _static_text(invalid_row).startswith(
            "Config has an invalid [network] ssl_verify value ('[/x]')"
        )
        assert select.selection is None
        assert _static_text(select.query_one("SelectCurrent #label", Static)) == (
            "Choose a mode"
        )
        assert screen._category_has_unsaved_changes(_NETWORK) is False

        select.focus()
        rows = [value for _, value in NETWORK_TLS_MODE_OPTIONS]
        down = ["down"] * (rows.index(mode) + 1)  # row 0 is the prompt
        await pilot.press("enter", *down, "enter")
        await pilot.pause()
        assert select.value == mode
        assert NETWORK_PANEL.pending(screen) == {"mode": mode}
        assert screen._category_has_unsaved_changes(_NETWORK) is True
        rail = screen.query_one("#settings-category-network", Button)
        assert str(rail.label).endswith(" *")

        select.value = Select.NULL  # the prompt row
        await pilot.pause()
        assert select.value == mode
        assert NETWORK_PANEL.pending(screen) == {"mode": mode}

        if mode == "verify":
            screen.action_settings_save_category()
            assert _saved_ssl_verify() is True
            assert screen._category_has_unsaved_changes(_NETWORK) is False


def _saved_ssl_verify():
    """``[network] ssl_verify`` as written to this private profile's config."""
    return SettingsConfigAdapter().load(force_reload=True)["network"]["ssl_verify"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ssl_verify",
    [
        "/var/root/ca.pem",  # unreadable: the patched probe raises PermissionError
        "~nosuchuser/ca.pem",  # expanduser raises RuntimeError
        "a" * 5000,  # is_file raises OSError (name too long)
        "~no\x00such/ca.pem",  # expanduser raises ValueError
        "/certs/a\x00b.pem",  # is_file answers False
    ],
    ids=["unreadable", "no-such-user", "too-long", "nul-user", "nul"],
)
@private_profile_test
async def test_network_with_an_unprobeable_ca_path_reads_as_invalid(
    request, monkeypatch, ssl_verify
) -> None:
    """TASK-41050 review I1: a saved CA path the loader could not probe raised
    while the rail composed, so the whole Settings screen failed to load. It is
    an invalid value: no mode is shown, and Custom CA refuses it on ``s``."""
    probe = Path.is_file

    def is_file(path, *args, **kwargs):
        if str(path) == "/var/root/ca.pem":
            raise PermissionError(13, "Permission denied", str(path))
        return probe(path, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", is_file)
    # Hand-edited: the app's own writer cannot put a NUL in the file.
    assert SettingsConfigAdapter().save_sections({"network": {"ssl_verify": "edit-me"}})
    config_path = config_module._get_effective_config_path()
    text = config_path.read_text(encoding="utf-8")
    assert text.count('"edit-me"') == 1
    config_path.write_text(
        text.replace('"edit-me"', json.dumps(ssl_verify)), encoding="utf-8"
    )
    config_module.load_settings(force_reload=True)
    app = _build_test_app()
    assert app.app_config["network"]["ssl_verify"] == ssl_verify
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        screen = _active_destination_screen(host)
        assert screen.query("#settings-category-network"), "Settings failed to load"
        await _click_settings_category(pilot, "network")
        toasts = _capture_toasts(screen, monkeypatch)
        select = screen.query_one("#settings-network-ssl-mode", Select)
        assert select.selection is None  # neither Verify nor Disable
        assert screen.query_one("#settings-network-invalid-row", Static)
        assert NETWORK_PANEL.effective_values(screen).mode == "invalid"
        assert screen._category_has_unsaved_changes(_NETWORK) is False

        select.value = "custom-ca"  # keeps the saved path
        await pilot.pause()
        screen.action_settings_save_category()
        assert [severity for _, severity in toasts] == ["error"]
        assert _saved_ssl_verify() == ssl_verify


@pytest.mark.asyncio
@private_profile_test
async def test_network_s_with_a_ca_path_typed_over_an_invalid_value_asks_for_a_mode(
    request, monkeypatch
) -> None:
    """TASK-41050 review M2: a moved CA file is the usual invalid value, and
    typing its new path then ``s`` answered "No Settings changes to save."."""
    ssl_verify = "/nope/ca.pem"
    toast = "ssl_verify value is invalid — choose a mode and save."
    assert SettingsConfigAdapter().save_sections({"network": {"ssl_verify": ssl_verify}})
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_network(host, pilot)
        toasts = _capture_toasts(screen, monkeypatch)
        path = screen.query_one("#settings-network-ca-path", Input)
        path.value = "/new/ca.pem"
        await pilot.pause()
        screen.action_settings_save_category()
        assert toasts == [(toast, "error")]
        assert _saved_ssl_verify() == ssl_verify

        path.value = ""  # typed back: nothing is edited
        await pilot.pause()
        screen.action_settings_save_category()
        assert toasts[1:] == [("No Settings changes to save.", "information")]


@pytest.mark.asyncio
@private_profile_test
async def test_network_s_after_a_hop_ignores_a_ca_path_no_mode_uses(
    request, monkeypatch
) -> None:
    """TASK-41050 review N1: a path typed under Verify is no edit (no ``*``, and
    ``r`` has nothing to revert), so ``s`` has nothing to save. Review N3: it is
    still staged after a hop, so the box shows it."""
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_network(host, pilot)
        screen.query_one("#settings-network-ca-path", Input).value = "/new/ca.pem"
        await pilot.pause()
        assert screen._category_has_unsaved_changes(_NETWORK) is False
        await _click_settings_category(pilot, "appearance")
        await _click_settings_category(pilot, "network")
        path = screen.query_one("#settings-network-ca-path", Input)
        assert path.value == "/new/ca.pem"
        toasts = _capture_toasts(screen, monkeypatch)
        screen.query_one("#settings-category-network", Button).focus()
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert toasts == [("No Settings changes to save.", "information")]
        assert _saved_ssl_verify() is True


@pytest.mark.asyncio
@pytest.mark.parametrize("clear", [False, True], ids=["shown", "cleared"])
@private_profile_test
async def test_network_custom_ca_after_a_hop_saves_what_the_box_shows(
    request, tmp_path, monkeypatch, clear
) -> None:
    """TASK-41050 review N3: the box came back empty after a hop while the typed
    path stayed staged, so picking Custom CA saved a path nobody could see."""
    ca = tmp_path / "corp-ca.pem"
    ca.write_text("# corp ca")
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_network(host, pilot)
        screen.query_one("#settings-network-ca-path", Input).value = str(ca)
        await pilot.pause()
        await _click_settings_category(pilot, "appearance")
        await _click_settings_category(pilot, "network")
        toasts = _capture_toasts(screen, monkeypatch)
        path = screen.query_one("#settings-network-ca-path", Input)
        if clear:
            path.value = ""
            await pilot.pause()
        screen.query_one("#settings-network-ssl-mode", Select).value = "custom-ca"
        await pilot.pause()
        screen.action_settings_save_category()
        if clear:
            assert _saved_ssl_verify() is True  # nothing written
            assert toasts == [("Custom CA bundle requires a file path.", "error")]
        else:
            assert _saved_ssl_verify() == str(ca)
            assert path.value == str(ca)  # what was saved is what is shown


@pytest.mark.asyncio
@private_profile_test
async def test_network_opens_with_the_ssl_verify_saved_on_disk(request) -> None:
    """TASK-41050: ``load_settings`` dropped ``[network]``, so a restart showed
    "Verify" whatever was saved. With ``s`` a no-op on an unedited category,
    verification saved off could then not be turned back on in one step."""
    assert SettingsConfigAdapter().save_sections({"network": {"ssl_verify": False}})
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_network(host, pilot)
        select = screen.query_one("#settings-network-ssl-mode", Select)
        assert select.value == "off"
        warning = screen.query_one("#settings-network-warning", Static)
        assert _static_text(warning).startswith("Verification is DISABLED")

        select.value = "verify"
        await pilot.pause()
        screen.action_settings_save_category()
        assert _saved_ssl_verify() is True


@pytest.mark.asyncio
@private_profile_test
async def test_network_pick_back_to_verify_after_a_save_is_staged_and_saved(
    request, monkeypatch
) -> None:
    """Review N6: after "off" was saved, picking "verify" again (the value the
    card first showed) was dropped as a mount echo, and the next ``s`` wrote
    false again while toasting success. Every user pick is an edit."""
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_network(host, pilot)
        toasts = _capture_toasts(screen, monkeypatch)
        select = screen.query_one("#settings-network-ssl-mode", Select)
        rail = screen.query_one("#settings-category-network", Button)
        warning = screen.query_one("#settings-network-warning", Static)

        select.value = "off"
        await pilot.pause()
        screen.action_settings_save_category()
        assert _saved_ssl_verify() is False

        select.value = "verify"
        await pilot.pause()
        assert NETWORK_PANEL.pending(screen) == {"mode": "verify"}
        assert str(rail.label).endswith(" *")
        assert "Network" in unsaved_settings_titles(screen)
        assert _static_text(warning) == ""  # no "Verification is DISABLED"

        screen.action_settings_save_category()
        assert _saved_ssl_verify() is True
        assert toasts[-1] == ("Network TLS setting saved.", "information")
        assert screen._category_has_unsaved_changes(_NETWORK) is False
        assert not str(rail.label).endswith(" *")


@pytest.mark.asyncio
@private_profile_test
async def test_network_ca_path_typed_back_after_a_save_is_staged_and_saved(
    request, tmp_path
) -> None:
    """Review N6 on the CA path Input: after another bundle was saved, typing
    the path the card first showed is an edit, and ``s`` writes it."""
    first, second = tmp_path / "first-ca.pem", tmp_path / "second-ca.pem"
    first.write_text("# first ca")
    second.write_text("# second ca")
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        screen = _active_destination_screen(host)
        screen._app_config_update_target().update({"network": {"ssl_verify": str(first)}})
        await _click_settings_category(pilot, "network")
        path = screen.query_one("#settings-network-ca-path", Input)
        assert path.value == str(first)

        path.value = str(second)
        await pilot.pause()
        screen.action_settings_save_category()
        assert _saved_ssl_verify() == str(second)

        path.value = str(first)
        await pilot.pause()
        assert NETWORK_PANEL.pending(screen) == {"ca_bundle_path": str(first)}
        assert "Network" in unsaved_settings_titles(screen)
        screen.action_settings_save_category()
        assert _saved_ssl_verify() == str(first)
        assert screen._category_has_unsaved_changes(_NETWORK) is False


# --- Providers & Models' ADR-303 save behaviour (TASK-1378.2) ------------
# Pinned through the real screen before the category moved onto its
# registered panel, and unchanged by the move: a staged draft ("Draft — save
# with s"); an edit marks the rail, counts on the banner (no "revert with r":
# the scope fills the row) and makes the quit prompt name the category; a
# category hop keeps it without asking; s saves, r discards after asking.

_PM = SettingsCategoryId.PROVIDERS_MODELS
_PM_SCOPE = (
    "Applies to new and unused open chats · used chats keep theirs (Console: Alt+M)"
)
_PM_SAVED_TOAST = (
    "Provider and model settings saved: new chats and open chats nobody has "
    "used yet take them; chats with work keep their own settings (change them "
    "in Console with Alt+M)."
)


def _providers_app():
    """A keyless local provider whose saved model is ``model-a``."""
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        **app.app_config.get("chat_defaults", {}),
        "provider": "llama_cpp",
        "model": "model-a",
    }
    api_settings = app.app_config.setdefault("api_settings", {})
    api_settings["llama_cpp"] = {**api_settings.get("llama_cpp", {}), "model": "model-a"}
    return app


async def _open_providers(host, pilot) -> SettingsScreen:
    await _settle_settings(pilot)
    await _click_settings_category(pilot, _PM.value)
    screen = _active_destination_screen(host)
    await _wait_for_selector(screen, pilot, "#settings-model-value", timeout=30.0)
    await _settle_settings(pilot)
    return screen


def _rail_marked(screen) -> bool:
    rail = screen.query_one(f"#settings-category-{_PM.value}", Button)
    return str(rail.label).endswith(" *")


def _capture_persists(monkeypatch, result) -> list[dict]:
    """Patch the writer on the settings_screen module, as existing tests do."""
    calls: list[dict] = []

    def _persist(setup_mutation, **kwargs):
        calls.append(kwargs)
        return result

    monkeypatch.setattr(
        settings_screen_module, "persist_provider_settings_atomic", _persist
    )
    return calls


@pytest.mark.asyncio
@private_profile_test
async def test_providers_models_commit_model_and_copy_are_pinned(request) -> None:
    """The badge, both scope lines, the guided copy and what s, r and t do."""
    screen = SettingsScreen(_providers_app())
    assert screen._persistence_badge(_PM) == "Draft — save with s"
    assert screen._category_state_scope_text(_PM) == _PM_SCOPE
    assert screen._guided_action_message(_PM) == "Guided edits: change a field first."
    assert screen._category_state_banner_text(_PM) == (
        f"State: No changes · edits save with s | {_PM_SCOPE}"
    )
    for action in ("save", "revert", "test"):
        assert SettingsScreen._category_action_supported(_PM, action) is True
    assert screen._category_footer_shortcuts(_PM) == (
        ("s", "save category"),
        ("r", "revert category"),
        ("t", "test provider"),
    )

    draft = SettingsDraft(category=_PM)
    draft.set_value("model", "model-a", "model-b")
    screen._settings_drafts[_PM] = draft
    assert screen._category_has_unsaved_changes(_PM) is True
    assert screen._guided_action_message(_PM) == "Guided edits: Save or Revert changes."
    assert screen._category_state_banner_text(_PM) == (
        f"State: Draft — save with s · 1 unsaved | {_PM_SCOPE}"
    )
    assert "Providers & Models" in unsaved_settings_titles(screen)

    revisit = SettingsScreen(_providers_app())
    revisit.restore_state(screen.save_state())
    assert revisit._category_has_unsaved_changes(_PM) is True

    # Snapshot preferences live outside the draft and are unsaved edits too.
    snapshot = SettingsScreen(_providers_app())
    snapshot._snapshot_preferences_loaded = type(
        "Loaded", (), {"enabled": True, "keep_count": 5}
    )()
    snapshot._snapshot_preferences_raw = (True, "7")
    assert snapshot._category_has_unsaved_changes(_PM) is True
    assert "Providers & Models" in unsaved_settings_titles(snapshot)


@pytest.mark.asyncio
@private_profile_test
async def test_providers_models_edit_marks_the_rail_banner_and_quit_prompt(
    request,
) -> None:
    """Opening is clean (no mount echo is an edit); a typed model marks the
    rail and banner, the quit prompt names the category, and a hop away and
    back keeps the edit without asking."""
    host = DestinationHarness(_providers_app(), "settings")
    async with host.run_test(size=(211, 44)) as pilot:
        screen = await _open_providers(host, pilot)
        model = screen.query_one("#settings-model-value", Input)
        assert model.value == "model-a"
        assert screen._category_has_unsaved_changes(_PM) is False
        assert not _rail_marked(screen)
        assert "Providers & Models" not in unsaved_settings_titles(screen)

        model.value = "model-b"
        await pilot.pause()
        assert screen._category_has_unsaved_changes(_PM) is True
        assert _rail_marked(screen)
        banner = screen.query_one("#settings-category-state-banner", Static)
        assert _static_text(banner) == (
            f"State: Draft — save with s · 1 unsaved | {_PM_SCOPE}"
        )
        assert _static_text(
            screen.query_one("#settings-selected-category-draft-status", Static)
        ) == "Unsaved changes"

        quit_flow = host.run_worker(screen.confirm_quit(), exit_on_error=False)
        await pilot.pause(0.3)
        prompt = host.screen
        assert isinstance(prompt, ConfirmationDialog)
        assert "Providers & Models" in prompt.message
        await pilot.click("#cancel-button")  # Keep editing
        await pilot.pause(0.2)
        assert await quit_flow.wait() is False

        await _click_settings_category(pilot, "appearance")
        assert screen.active_category == "appearance"  # no leave prompt
        assert _rail_marked(screen)
        screen = await _open_providers(host, pilot)
        assert screen.query_one("#settings-model-value", Input).value == "model-b"
        assert screen._category_has_unsaved_changes(_PM) is True


@pytest.mark.asyncio
@private_profile_test
async def test_providers_models_s_saves_through_the_screens_writer_seam(
    request, monkeypatch
) -> None:
    """``s`` pressed through the pilot reaches a writer patched on the
    settings_screen module (the idiom four existing files use)."""
    calls = _capture_persists(monkeypatch, ConfigMutationResult(True, True, None))
    host = DestinationHarness(_providers_app(), "settings")
    async with host.run_test(size=(211, 44)) as pilot:
        screen = await _open_providers(host, pilot)
        toasts = _capture_toasts(screen, monkeypatch)
        screen.query_one("#settings-model-value", Input).value = "model-b"
        await pilot.pause()
        rail = screen.query_one(f"#settings-category-{_PM.value}", Button)
        rail.focus()
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert [(c["provider"], c["model"]) for c in calls] == [("llama_cpp", "model-b")]
        assert (_PM_SAVED_TOAST, "information") in toasts
        assert screen._provider_save_result == PROVIDER_SAVED_COPY
        assert screen._category_has_unsaved_changes(_PM) is False
        assert not _rail_marked(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_providers_models_save_failure_keeps_the_draft_and_r_discards_after_asking(
    request, monkeypatch
) -> None:
    calls = _capture_persists(
        monkeypatch, ConfigMutationResult(False, False, "before_replace")
    )
    host = DestinationHarness(_providers_app(), "settings")
    async with host.run_test(size=(211, 44)) as pilot:
        screen = await _open_providers(host, pilot)
        toasts = _capture_toasts(screen, monkeypatch)
        model = screen.query_one("#settings-model-value", Input)
        model.value = "model-b"
        await pilot.pause()
        screen.action_settings_save_category()
        assert len(calls) == 1
        failure = (
            "Provider settings not fully applied: the file was not written. "
            "Draft retained; check config access and retry."
        )
        assert toasts == [(failure, "error")]
        assert screen._category_has_unsaved_changes(_PM) is True
        assert _rail_marked(screen)

        screen.action_settings_revert_category()
        await pilot.pause(0.2)
        prompt = host.screen
        assert isinstance(prompt, ConfirmationDialog)
        assert prompt.message == "Discard all unsaved changes to Providers & Models?"
        await pilot.click("#cancel-button")  # Keep editing
        await pilot.pause(0.2)
        assert screen._category_has_unsaved_changes(_PM) is True
        assert model.value == "model-b"

        toasts.clear()
        screen.action_settings_revert_category()
        await pilot.pause(0.2)
        await pilot.click("#confirm-button")  # Discard changes
        await _settle_settings(pilot)
        assert screen._category_has_unsaved_changes(_PM) is False
        assert not _rail_marked(screen)
        assert ("Settings category changes reverted.", "information") in toasts
        assert screen.query_one("#settings-model-value", Input).value == "model-a"


@pytest.mark.asyncio
@private_profile_test
async def test_providers_models_s_and_r_with_nothing_unsaved_say_so(
    request, monkeypatch
) -> None:
    calls = _capture_persists(monkeypatch, ConfigMutationResult(True, True, None))
    host = DestinationHarness(_providers_app(), "settings")
    async with host.run_test(size=(211, 44)) as pilot:
        screen = await _open_providers(host, pilot)
        toasts = _capture_toasts(screen, monkeypatch)
        screen.action_settings_save_category()
        assert calls == []
        assert toasts == [("No Settings changes to save.", "information")]
        assert screen._provider_save_result == PROVIDER_NO_CHANGES_COPY

        toasts.clear()
        screen.action_settings_revert_category()
        await pilot.pause(0.2)
        assert not isinstance(host.screen, ConfirmationDialog)
        assert toasts == [("No Settings changes to revert.", "information")]


def _saved_chat_model():
    """``[chat_defaults] model`` as written to this private profile's config."""
    return SettingsConfigAdapter().load(force_reload=True)["chat_defaults"]["model"]


@pytest.mark.asyncio
@private_profile_test
async def test_providers_models_model_typed_back_after_a_save_is_staged_and_saved(
    request,
) -> None:
    """1378.1's N6 shape on this category's controls, with the real writer:
    after another model was saved, typing back the model the card first
    showed is an edit (rail ``*``, quit guard), and ``s`` writes it."""
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    host = DestinationHarness(_providers_app(), "settings")
    async with host.run_test(size=(211, 44)) as pilot:
        screen = await _open_providers(host, pilot)
        model = screen.query_one("#settings-model-value", Input)
        model.value = "model-b"
        await pilot.pause()
        screen.action_settings_save_category()
        await pilot.pause()
        assert _saved_chat_model() == "model-b"
        assert screen._category_has_unsaved_changes(_PM) is False

        model.value = "model-a"
        await pilot.pause()
        assert screen._category_has_unsaved_changes(_PM) is True
        assert _rail_marked(screen)
        assert "Providers & Models" in unsaved_settings_titles(screen)
        screen.action_settings_save_category()
        await pilot.pause()
        assert _saved_chat_model() == "model-a"
        assert screen._category_has_unsaved_changes(_PM) is False
        assert not _rail_marked(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_providers_models_unreadable_snapshot_preferences_keep_the_reload_revert(
    request, monkeypatch
) -> None:
    """TASK-1378.2 review I1: while snapshot preferences cannot be read, ``r``
    reloads them, and the Inspector's Revert says so and stays enabled after
    every refresh of the Save/Revert pair, the card's own deferred one too."""
    from tldw_chatbook.LLM_Management import snapshot_settings

    def _unreadable(*args, **kwargs):
        raise ValueError("unreadable snapshot preferences")

    monkeypatch.setattr(snapshot_settings, "load_snapshot_preferences", _unreadable)
    host = DestinationHarness(_providers_app(), "settings")
    async with host.run_test(size=(211, 44)) as pilot:
        screen = await _open_providers(host, pilot)
        assert screen._snapshot_preferences_unavailable is True

        def revert_state() -> tuple[str, bool]:
            revert = screen.query_one("#settings-revert-category", Button)
            return str(revert.label), revert.disabled

        reload = ("Revert (r) — reload preferences", False)
        assert revert_state() == reload
        screen._update_guided_action_widgets()  # the card schedules it alone
        assert revert_state() == reload


@pytest.mark.asyncio
@private_profile_test
async def test_revert_category_refuses_a_category_its_panel_serves(request) -> None:
    """TASK-1378.2 review M3: ``_revert_category`` would pop a registered
    category's draft and toast "reverted" without repainting it; the panel's
    ``revert`` owns that discard, so the screen's path refuses and the draft
    stays (on a mounted screen, so the old path runs to its end; rev2 N2)."""
    host = DestinationHarness(_providers_app(), "settings")
    async with host.run_test(size=(211, 44)) as pilot:
        await _settle_settings(pilot)
        screen = _active_destination_screen(host)
        for category in CATEGORY_PANELS:
            draft = SettingsDraft(category=category)
            draft.set_value("probe", "saved", "edited")
            screen._settings_drafts[category] = draft
            try:
                screen._revert_category(category)
            except ValueError as exc:
                refused = "registered panel" in str(exc)
            else:
                refused = False
            assert refused, category
            assert screen._settings_drafts.get(category) is draft, category


# --- The backup's unsaved-work check (TASK-41049) ------------------------
# Every category answers it, showing or not. A category or control nobody
# classified, a save in flight and a dialog's fields are unknown, never clean.

_UNKNOWN = (UnsavedEditor("Editor", "unknown-editor-state"),)
_UNSAVED = (UnsavedEditor("Settings", "needs-user-save-discard"),)


def _checked(screen) -> tuple[UnsavedEditor, ...]:
    return probe_unsaved_editors(editors=(screen,))


async def _open_settings(host, pilot) -> SettingsScreen:
    await _settle_settings(pilot)
    return _active_destination_screen(host)


def test_every_settings_category_has_an_unsaved_answer() -> None:
    """A category added without a row in ``PANES`` fails here, and until it
    has one the check answers unknown for it (next test)."""
    from tldw_chatbook.UI.Settings_Modules import unsaved_state

    assert set(unsaved_state.PANES) == set(SettingsCategoryId)


@pytest.mark.asyncio
@private_profile_test
async def test_a_category_or_control_without_an_answer_is_unknown(
    request, monkeypatch
) -> None:
    from tldw_chatbook.UI.Settings_Modules import unsaved_state

    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        await _click_settings_category(pilot, "about")
        assert _checked(screen) == ()
        with monkeypatch.context() as patch:
            patch.delitem(unsaved_state.PANES, SettingsCategoryId.ABOUT)
            assert _checked(screen) == _UNKNOWN
        patched = Input(id="settings-about-nickname")
        await screen.query_one("#settings-about-card").mount(patched)
        await pilot.pause()  # its own mount messages are not what answers
        assert _checked(screen) == _UNKNOWN
        await patched.remove()
        assert _checked(screen) == ()


def test_a_pane_row_is_a_pattern_only_where_ids_are_made_from_data() -> None:
    from fnmatch import fnmatchcase

    from tldw_chatbook.UI.Settings_Modules.unsaved_state import PANES
    from tldw_chatbook.UI.Speech.settings_speech_tts import GLOBAL_TTS_PROVIDER_FIELD_IDS
    from tldw_chatbook.Web_Scraping.search_backend_settings import BACKENDS

    def rows(pane):
        return (*pane.staged, *pane.form, *pane.view)

    patterns = {row for pane in PANES.values() for row in rows(pane) if set(row) & set("*?[")}
    assert patterns == {
        "settings-mc-auto-*",  # one per provider
        "settings-mc-write-*",
        "web-search-*_*",  # one per search backend field
        *(f"settings-speech-{provider}-*" for provider in GLOBAL_TTS_PROVIDER_FIELD_IDS),
        "settings-workspace-excl-path-*",  # one per folder binding
        "personal-context-authority-[0-9]*",  # one per scope
        "settings-imagegen-enabled-*",  # one per backend
        "settings-imagegen-field-*",  # one per backend field
        "settings-videogen-enabled-*",
        "settings-videogen-field-*",
    }
    fields = [field.key for spec in BACKENDS.values() for field in spec.fields]
    assert fields and all(fnmatchcase(f"web-search-{key}", "web-search-*_*") for key in fields)
    for made_up in (
        "settings-console-rvfk",
        "settings-provider-rvfk",
        "settings-library-rag-rvfk",
        "mcp-rail-rvfk",
    ):
        assert not any(
            fnmatchcase(made_up, row) for pane in PANES.values() for row in rows(pane)
        ), made_up


#: Every worker group these modules name that only reads, loads, asks or
#: discards. A new group goes here or in ``unsaved_state.SAVE_WORKER_GROUPS``.
_READ_ONLY_WORKER_GROUPS = {
    "agent-runs-reconcile",
    "mcp-adv-section",
    "mcp-detail-disarm",
    "mcp-import-file",  # reads a file into the import form
    "mcp-inspector-test-panel",
    "mcp-lifecycle",  # connects a saved server
    "mcp-lifecycle-observe",
    "mcp-lifecycle-sync",
    "mcp-overview-refit",
    "mcp-recovery-preview",
    "mcp-tool-clear",
    "mcp-tool-test-preview",
    "mcp-tool-test-preview-revoke",
    "mcp-workbench-restore",
    "mcp_workbench_reload",
    "personal-context-delete-confirm",
    "personal-context-export-picker",
    "personal-context-fresh-confirm",
    "personal-context-provenance-read",
    "personal-context-recovery-picker",
    "personal-context-remove-confirm",
    "personal-context-settings-load",
    "project-index-cleanup",
    "project-index-load",
    "raw-config-inspect",
    "semantic-consent-*",
    "server-switch-test",
    "settings-audio-cpp-package-scan",
    "settings-category-panes",
    "settings-diagnostics-validate-reload",
    "settings-encryption-state",
    "settings-endpoint-probe",
    "settings-hooks-load",
    "settings-hooks-review",
    "agents-routing-probe",
    "settings-imagegen-key-source",
    "settings-imagegen-load",
    "settings-local-model-preview",
    "settings-manual-sync-confirm",  # previews and asks before the run worker starts
    "settings-manual-sync-preview",
    "settings-manual-sync-run",  # sends saved Notes and Chat rows
    "settings-model-discovery",
    "settings-openai-reconnect-pending",
    "settings-openai-reconnect-preview",
    "settings-privacy-check",
    "settings-prompt-summary",
    "settings-rag-backfill",  # rebuilds an index from saved rows
    "settings-rag-index-status",
    "settings-rag-recovery-review",
    "settings-reading-bookmark-dialog",  # delegates every confirmed write to the run worker
    "settings-skill-trust-status",
    "settings-speech-category-leave",
    "settings-speech-open-lab",
    "settings-speech-profile-choices",
    "settings-speech-provider-leave",
    "settings-ssh-probe-*",
    "settings-storage-check",
    "settings-sync-rows-refresh",
    "settings-theme-back",
    "settings-theme-category-leave",
    "settings-theme-scan",
    "settings-tool-pack-composition-wait",
    "settings-tool-profiles-list",
    "settings-tool-profiles-render",
    "settings-tools-hub-add-server",  # opens the form
    "settings-tools-hub-reload",
    "settings-tools-hub-test-tool",  # opens the form
    "settings-videogen-key-source",
    "settings-videogen-load",
    "settings_audio_preview",
    "speech-tts-custom-id-rebuild-*",
    "web-search-probe",
    "workspace-readiness-poll",
}

#: Workers without a group; one that saves needs a flag the check reads.
_UNGROUPED_WORKERS = {
    "category_panels.revert",  # discards
    "media_gen_actions.try_revert_media_gen_category",  # discards
    "settings_screen._handle_about_link",
    "settings_screen._image_gen_probe_worker",
    "settings_screen._persist_model_catalog_section_values",  # its running flag
    "settings_screen._video_gen_probe_worker",
}


def _worker_groups(module) -> tuple[set[str], set[str]]:
    """The groups a module runs workers in, and its functions that name none."""
    import ast
    import inspect

    def names(value) -> set[str]:
        if isinstance(value, ast.IfExp):
            return names(value.body) | names(value.orelse)
        if isinstance(value, ast.JoinedStr):
            return {"".join(p.value if isinstance(p, ast.Constant) else "*" for p in value.values)}
        if isinstance(value, ast.Name):
            return {getattr(module, value.id)}
        return {value.value}

    groups, ungrouped = set(), set()

    def visit(node, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = f"{module.__name__.rsplit('.', 1)[1]}.{node.name}"
            if any(getattr(d, "id", "") == "work" for d in node.decorator_list):
                ungrouped.add(function)
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in ("run_worker", "work"):
                given = [k.value for k in node.keywords if k.arg == "group"]
                groups.update(*map(names, given))
                ungrouped.update(() if given else (function,))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(ast.parse(inspect.getsource(module)), "")
    return groups, ungrouped


def _settings_modules() -> list:
    """Every module a Settings pane is built from."""
    import importlib
    from pathlib import Path

    package = Path(settings_screen_module.__file__).parents[2]
    modules = []
    for pattern in (
        "UI/Screens/settings_*.py",
        "UI/Settings_Modules/*.py",
        "UI/MCP_Modules/*.py",
        "Widgets/Settings_Widgets/*.py",
        "Widgets/settings_*.py",
    ):
        paths = sorted(package.glob(pattern))
        assert paths, pattern
        for path in paths:
            dotted = ".".join(path.relative_to(package.parent).with_suffix("").parts)
            modules.append(importlib.import_module(dotted))
    return modules


def test_every_settings_worker_group_is_a_save_or_read_only() -> None:
    from tldw_chatbook.UI.Settings_Modules import unsaved_state

    groups, ungrouped = set(), set()
    for module in _settings_modules():
        named, without = _worker_groups(module)
        groups |= named
        ungrouped |= without
    saves = unsaved_state.SAVE_WORKER_GROUPS
    assert groups - saves == _READ_ONLY_WORKER_GROUPS
    assert ungrouped == _UNGROUPED_WORKERS
    assert saves <= groups


#: Fields of a form the user opened, which has no baseline to compare with:
#: while one is open the check has no answer, on purpose (TASK-41049).
_OPEN_FORM_FIELDS = {
    *("mcp-form-id", "mcp-form-command", "mcp-form-args", "mcp-form-env"),
    *("mcp-import-text", "mcp-schema-raw"),
    *("mcp-srv-id", "mcp-srv-name", "mcp-srv-transport", "mcp-srv-url"),
    *("mcp-srv-enabled", "mcp-slot-secret-*", "mcp-slot-name", "mcp-slot-display"),
    *("mcp-slot-kind", "mcp-slot-privilege", "mcp-slot-required"),
    *("personal-context-kind", "personal-context-scope", "personal-context-subject"),
    *("personal-context-value", "personal-context-polarity"),
    *("personal-context-sync-mode", "personal-context-visibility"),
    "personal-context-retention",
}


def _editable_ids(module, editable: set[str]) -> set[str]:
    """The ids a module writes for its editable controls, dialogs aside:
    ``Input(id="x")``, or ``super().__init__(id="x")`` in a control's class.
    ``*`` stands for each value put into an f-string. An id from a name, a call
    or a helper, and a control without one, are not seen: only the category
    sweep meets those, and only where opening the category mounts them."""
    import ast
    import inspect

    from textual.screen import ModalScreen

    ids = set()

    def visit(node, owner):
        if isinstance(node, ast.ClassDef):
            cls = getattr(module, node.name, None)
            if isinstance(cls, type) and issubclass(cls, ModalScreen):
                return
            owner = node.name
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if (owner if name == "__init__" else name) in editable:
                for value in (k.value for k in node.keywords if k.arg == "id"):
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        ids.add(value.value)
                    elif isinstance(value, ast.JoinedStr):
                        parts = (
                            p.value if isinstance(p, ast.Constant) else "*"
                            for p in value.values
                        )
                        ids.add("".join(parts))
        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(ast.parse(inspect.getsource(module)), "")
    return ids


def test_every_settings_control_has_a_row_whatever_opens_it() -> None:
    """TASK-62615: the workspace description had no row, so a selected
    workspace refused every backup; no sweep of the panes selects one. Any
    category's row will do here; the check itself asks the showing one's."""
    from fnmatch import fnmatchcase

    from tldw_chatbook.UI.Settings_Modules.unsaved_state import EDITABLE, PANES

    modules = _settings_modules()  # imported first, so their subclasses exist
    pending = list(EDITABLE)
    editable: set[str] = set()
    while pending:
        cls = pending.pop()
        if cls.__name__ not in editable:
            editable.add(cls.__name__)
            pending.extend(cls.__subclasses__())
    ids = set().union(*(_editable_ids(module, editable) for module in modules))
    rows = {row for p in PANES.values() for row in (*p.staged, *p.form, *p.view)}
    unlisted = {
        i
        for i in ids
        # Made from data: a value put in fits a pattern, or a row spells it out.
        if not any(
            fnmatchcase(i.replace("*", "0"), row) or fnmatchcase(row, i) for row in rows
        )
    }
    assert unlisted == _OPEN_FORM_FIELDS | {"settings-category-search"}


@pytest.mark.asyncio
@private_profile_test
async def test_drafts_of_hidden_categories_count_until_saved_or_reverted(
    request, monkeypatch
) -> None:
    """Two categories are staged; each stays unsaved from any other category,
    and only a landed Save and a confirmed Revert clear them."""
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        await _click_settings_category(pilot, "console-behavior")
        runs = screen.query_one("#settings-console-max-parallel-runs", Input)
        runs.value = "7"
        assert _checked(screen) == _UNKNOWN  # not delivered to the draft yet
        await pilot.pause()
        assert _checked(screen) == _UNSAVED
        await _click_settings_category(pilot, "appearance")
        screen.query_one("#settings-appearance-font-size", Input).value = "21"
        await pilot.pause()
        await _click_settings_category(pilot, "about")
        assert _checked(screen) == _UNSAVED

        await _click_settings_category(pilot, "console-behavior")
        screen.action_settings_save_category(allow_text_entry_focus=True)
        await _settle_settings(pilot)
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )
        assert _checked(screen) == _UNSAVED  # Appearance still is

        await _click_settings_category(pilot, "appearance")
        screen.action_settings_revert_category(allow_text_entry_focus=True)
        await pilot.pause(0.2)
        assert _checked(screen) == _UNSAVED  # the question alone reverts nothing
        await pilot.click("#confirm-button")
        await _settle_settings(pilot)
        assert _checked(screen) == ()
        await _click_settings_category(pilot, "console-behavior")
        assert _checked(screen) == ()
        # A message the pump has taken off the queue to look at is undelivered
        # too, and message_queue_size does not count it.
        runs = screen.query_one("#settings-console-max-parallel-runs", Input)
        with monkeypatch.context() as patch:
            patch.setattr(runs, "_pending_message", Input.Changed(runs, runs.value))
            assert runs.message_queue_size == 0
            assert _checked(screen) == _UNKNOWN
        assert _checked(screen) == ()


@pytest.mark.asyncio
@private_profile_test
async def test_a_settings_save_in_flight_is_unknown(request, monkeypatch) -> None:
    import asyncio

    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        assert _checked(screen) == ()
        for name in (
            "_hooks_saving",
            "_raw_cli_save_pending",
            "_snapshot_preferences_saving",
            "_model_catalog_save_running",
            "_rag_reindex_confirm_in_flight",
            "_category_pane_swap_pending",
        ):
            with monkeypatch.context() as patch:
                patch.setattr(screen, name, True)
                assert _checked(screen) == _UNKNOWN, name
        for name in ("_session_summary_pending_save", "_rag_profile_pending_activate"):
            with monkeypatch.context() as patch:
                patch.setattr(screen, name, "pending")
                assert _checked(screen) == _UNKNOWN, name
        with monkeypatch.context() as patch:
            patch.setattr(screen._permission_summary_write, "running", True)
            assert _checked(screen) == _UNKNOWN
        release = asyncio.Event()
        worker = screen.run_worker(release.wait, group="settings-dreams-model")
        await pilot.pause()
        assert _checked(screen) == _UNKNOWN
        release.set()
        await worker.wait()
        assert _checked(screen) == ()
        # What a save refused or failed to write is the user's, not in flight.
        with monkeypatch.context() as patch:
            patch.setattr(screen._permission_summary_write, "failed", True)
            assert _checked(screen) == _UNSAVED
        with monkeypatch.context() as patch:
            patch.setattr(screen, "_model_catalog_form_values", {"model_catalog": {}})
            assert _checked(screen) == _UNSAVED
