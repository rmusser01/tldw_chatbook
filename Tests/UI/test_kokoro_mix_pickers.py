"""Kokoro starter and saved mixes are voices in every live Kokoro picker."""

from __future__ import annotations

import asyncio
import hashlib
from types import SimpleNamespace

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Input, Select, Static

from Tests.private_profile import private_profile_test
from Tests.UI.speech_playground_fixtures import FakeTTSService, _resolved
from Tests.UI.test_speech_kokoro_defaults import KokoroHost
from tldw_chatbook.TTS import kokoro_voice_mix_store
from tldw_chatbook.TTS.effective_settings import TTSEffectiveSettingsResolver
from tldw_chatbook.TTS.kokoro_voice_mix import STARTER_MIXES, MixTerm
from tldw_chatbook.TTS.kokoro_voice_mix_store import (
    MixStore,
    SavedMix,
    kokoro_mix_choices,
    legacy_blend_selection,
    load_mix_store,
    new_mix_id,
    save_mix_store,
    upsert_mix,
)
from tldw_chatbook.TTS.legacy_catalogs import KOKORO_VOICE_OPTIONS, KOKORO_VOICES
from tldw_chatbook.TTS.preferences import TTSPreferencesSnapshot
from tldw_chatbook.TTS.studio_preferences import (
    StudioTTSLoadResult,
    StudioTTSLoadState,
    StudioTTSPreferencesSnapshot,
)
from tldw_chatbook.UI.Screens.stts_screen import STTSScreen
from tldw_chatbook.UI.Speech.speech_catalog_mixin import SpeechCatalogMixin
from tldw_chatbook.UI.Speech.speech_playground_pane import SpeechPlaygroundPane
from tldw_chatbook.UI.Speech.speech_settings_mixin import (
    is_kokoro_mix_voice,
    normalize_provider_voice_selection,
)
from tldw_chatbook.UI.Speech.speech_settings_pane import SpeechSettingsPane
from tldw_chatbook.UI.STTS_Window import AudioBookGenerationWidget
from tldw_chatbook.Widgets.Settings_Widgets.speech_tts_settings_panel import (
    _CUSTOM_ID_SENTINEL,
    SpeechTTSSettingsPanel,
)

NARRATOR = SavedMix(
    "a1b2c3d4e5f6", "Narrator", (MixTerm("af_nicole", 1.0), MixTerm("af_aoede", 0.2)), 0.9
)
OLD = SavedMix("0a0b0c0d0e0f", "Old", (MixTerm("af_bella", 1.0),), 1.0, deleted=True)
DUET = SavedMix(
    hashlib.sha1(b"Duet").hexdigest()[:12],
    "Duet",
    (MixTerm("af_bella", 0.6), MixTerm("af_sarah", 0.4)),
    1.0,
    legacy_key="Duet",
)
STARTER_IDS = tuple(f"mix:starter-{starter.slug}" for starter in STARTER_MIXES)
# The 54 voices, then the starters in STARTER_MIXES order, then active mixes by name.
KOKORO_ORDER = [*KOKORO_VOICES, *STARTER_IDS, DUET.voice_id, NARRATOR.voice_id]
RECIPE = "af_nicole+af_aoede(0.2)"


async def _wait_until(pilot, predicate) -> None:
    deadline = asyncio.get_running_loop().time() + 30.0
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await pilot.pause(0.01)
    raise AssertionError("condition did not become true")


@pytest.fixture
def mixes(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MixStore((NARRATOR, OLD, DUET))
    monkeypatch.setattr(kokoro_voice_mix_store, "load_mix_store", lambda path=None: store)


def test_playground_choices_include_starters_and_active_mixes(mixes) -> None:
    choices = SpeechCatalogMixin()._legacy_voice_choices("kokoro", KOKORO_VOICES)

    assert ("Grace · starter", "mix:starter-grace") in choices
    assert ("Narrator · mix", NARRATOR.voice_id) in choices
    assert OLD.voice_id not in {value for _label, value in choices}
    assert all(not value.startswith("blend:") for _label, value in choices)


class _AudiobookHost(App[None]):
    """The real audiobook widget, which embeds the character voice widget."""

    def compose(self) -> ComposeResult:
        yield AudioBookGenerationWidget()


def _values(select: Select) -> list[object]:
    return [value for _label, value in select._options if value is not Select.NULL]


async def _switch_audiobook_to_kokoro(pilot, app: App) -> AudioBookGenerationWidget:
    """Let the mount defaults land, then pick Kokoro on the real provider select."""
    widget = app.query_one(AudioBookGenerationWidget)
    await _wait_until(
        pilot, lambda: widget.query_one("#audiobook-format-select", Select).value == "m4b"
    )
    widget.query_one("#audiobook-provider-select", Select).value = "kokoro"
    pickers = [
        widget.query_one(select_id, Select)
        for select_id in (
            "#narrator-voice-select",
            "#character-voice-select",
            "#bulk-voice-select",
        )
    ]
    await _wait_until(
        pilot, lambda: all(NARRATOR.voice_id in _values(picker) for picker in pickers)
    )
    await pilot.pause()
    return widget


@pytest.mark.asyncio
@private_profile_test
async def test_audiobook_and_character_pickers_list_voices_then_starters_then_mixes(
    request, mixes
) -> None:
    app = _AudiobookHost()
    async with app.run_test(size=(120, 48)) as pilot:
        widget = await _switch_audiobook_to_kokoro(pilot, app)

        assert len(KOKORO_VOICES) == 54
        narrator = widget.query_one("#narrator-voice-select", Select)
        assert _values(narrator) == KOKORO_ORDER
        for select_id in ("#character-voice-select", "#bulk-voice-select"):
            values = _values(widget.query_one(select_id, Select))
            assert values == ["narrator", *KOKORO_ORDER], select_id


@pytest.mark.asyncio
@private_profile_test
async def test_narrator_rebuild_keeps_a_selected_mix_and_translates_a_stored_blend(
    request, mixes
) -> None:
    app = _AudiobookHost()
    async with app.run_test(size=(120, 48)) as pilot:
        widget = await _switch_audiobook_to_kokoro(pilot, app)
        narrator = widget.query_one("#narrator-voice-select", Select)

        narrator.value = NARRATOR.voice_id
        await pilot.pause()
        widget._update_voice_options("kokoro")
        await pilot.pause()
        assert narrator.value == NARRATOR.voice_id

        narrator.set_options([("Duet (stored)", "blend:Duet")])
        narrator.value = "blend:Duet"
        widget._update_voice_options("kokoro")
        await pilot.pause()
        assert _values(narrator) == KOKORO_ORDER
        assert narrator.value == DUET.voice_id

        # A mix is Kokoro-only: another provider falls back to its first voice.
        widget.query_one("#audiobook-provider-select", Select).value = "openai"
        await _wait_until(pilot, lambda: _values(narrator)[:1] == ["alloy"])
        await pilot.pause()
        assert narrator.value == "alloy"


@pytest.mark.parametrize("current", ["af_heart", NARRATOR.voice_id])
def test_settings_default_voice_lists_mixes_before_custom(mixes, current) -> None:
    panel = SimpleNamespace(
        state=SimpleNamespace(defaults=SimpleNamespace(voice_id=current))
    )

    options = SpeechTTSSettingsPanel._legacy_voice_options(panel, "kokoro")

    assert options[-2:] == [
        ("Narrator · mix", NARRATOR.voice_id),
        ("Custom…", _CUSTOM_ID_SENTINEL),
    ]
    assert ("Grace · starter", "mix:starter-grace") in options
    assert not any(label.endswith("(custom)") for label, _value in options)


@pytest.fixture
def kokoro_service(monkeypatch: pytest.MonkeyPatch) -> FakeTTSService:
    service = FakeTTSService()
    monkeypatch.setattr(
        SpeechPlaygroundPane, "_tts_service_factory", lambda self: _resolved(service)
    )
    monkeypatch.setattr(SpeechPlaygroundPane, "_check_higgs_installation", lambda self: None)
    return service


@pytest.mark.asyncio
@private_profile_test
async def test_blend_selection_translates_to_mix(request, mixes, kokoro_service) -> None:
    ids = tuple(value for _label, value in (*KOKORO_VOICE_OPTIONS, *kokoro_mix_choices()))
    assert (
        normalize_provider_voice_selection("kokoro", legacy_blend_selection("blend:Duet"), ids)
        == DUET.voice_id
    )

    host = KokoroHost("blend:Duet")
    async with host.run_test(size=(150, 65)) as pilot:
        voice = host.pane.query_one("#tts-voice-select", Select)
        await _wait_until(pilot, lambda: isinstance(voice.value, str))
        assert voice.value == DUET.voice_id


@pytest.mark.asyncio
@pytest.mark.parametrize("voice", ["mix:starter-grace", RECIPE])
async def test_effective_settings_accepts_kokoro_mix_and_recipe(voice) -> None:
    async def no_catalog(_provider_id: str):
        raise AssertionError("an exact selection must not read a catalog")

    resolved = await TTSEffectiveSettingsResolver().resolve_non_studio(
        global_preferences=TTSPreferencesSnapshot(
            provider_id="kokoro",
            model_mode="exact",
            model_id="kokoro",
            voice_mode="exact",
            voice_id=voice,
            response_format="wav",
            speed=1.0,
        ),
        global_preferences_revision=1,
        provider_revision_reader=lambda _provider_id: 1,
        catalog_reader=no_catalog,
    )

    assert resolved.provider_id == "kokoro"
    assert resolved.voice_id == voice


@pytest.mark.parametrize("voice", ["mix:starter-grace", RECIPE, "blend:Duet"])
def test_mix_ids_and_recipes_are_kokoro_only(voice) -> None:
    assert normalize_provider_voice_selection("openai", voice, (voice, "alloy")) == "alloy"
    assert normalize_provider_voice_selection("kokoro", voice, (voice, "af_bella")) == voice


@pytest.mark.parametrize(
    ("voice", "is_mix"),
    [
        ("Narrator (calm)", False),
        ("voice (1).wav", False),
        ("af_bella", False),
        (RECIPE, True),
        ("mix:starter-grace", True),
        ("blend:Duet", True),
    ],
)
def test_only_kokoro_mix_syntax_is_kokoro_only(voice, is_mix) -> None:
    assert is_kokoro_mix_voice(voice) is is_mix


@pytest.mark.parametrize(
    ("provider_id", "voice"),
    [("chatterbox", "Narrator (calm)"), ("alltalk", "voice (1).wav")],
)
def test_other_engines_ids_with_parentheses_stay_selectable(provider_id, voice) -> None:
    assert normalize_provider_voice_selection(provider_id, voice, ("default", voice)) == voice
    assert normalize_provider_voice_selection(provider_id, RECIPE, (RECIPE, voice)) == voice


class _StudioHost(App[None]):
    def compose(self) -> ComposeResult:
        yield SpeechSettingsPane(
            global_preferences=TTSPreferencesSnapshot.from_settings({}),
            load_result=StudioTTSLoadResult(
                StudioTTSPreferencesSnapshot(), StudioTTSLoadState.LOADED
            ),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("voice", ["mix:starter-grace", "MIX:Starter-Grace", RECIPE])
async def test_studio_exact_mix_voice_needs_kokoro(voice) -> None:
    app = _StudioHost()
    async with app.run_test(size=(120, 48)) as pilot:
        await pilot.pause()
        pane = app.query_one(SpeechSettingsPane)

        def candidate_for(provider_id: str):
            pane._apply_provider(provider_id)
            pane.query_one("#studio-tts-voice-mode", Select).value = "exact"
            pane.query_one("#studio-tts-voice-id", Input).value = voice
            return pane._collect_candidate(show_errors=True)

        assert candidate_for("openai") is None
        error = pane.query_one("#studio-tts-voice-id-error", Static)
        assert str(error.render()) == "Voice mixes are available only with Kokoro"

        candidate = candidate_for("kokoro")
        assert candidate is not None
        assert candidate.selection.voice_id == voice


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_id", "voice"),
    [("chatterbox", "Narrator (calm)"), ("alltalk", "voice (1).wav")],
)
async def test_studio_exact_voice_with_parentheses_is_not_a_mix(provider_id, voice) -> None:
    app = _StudioHost()
    async with app.run_test(size=(120, 48)) as pilot:
        await pilot.pause()
        pane = app.query_one(SpeechSettingsPane)
        pane._apply_provider(provider_id)
        pane.query_one("#studio-tts-voice-mode", Select).value = "exact"
        pane.query_one("#studio-tts-voice-id", Input).value = voice

        candidate = pane._collect_candidate(show_errors=True)
        assert candidate is not None
        assert candidate.selection.voice_id == voice


class _SpeechHost(App[None]):
    def __init__(self, context: dict[str, object]) -> None:
        super().__init__()
        self.profile_service = None
        self.screen_under_test = STTSScreen(self)
        self.screen_under_test.apply_navigation_context(context)

    async def on_mount(self) -> None:
        await self.push_screen(self.screen_under_test)

    async def _ensure_tts_profile_service(self):
        return None


@pytest.mark.asyncio
@private_profile_test
async def test_new_mix_visible_after_view_switch(
    request, monkeypatch: pytest.MonkeyPatch, tmp_path, kokoro_service
) -> None:
    path = tmp_path / "kokoro_voice_blends.json"
    monkeypatch.setattr(kokoro_voice_mix_store, "kokoro_ui_blend_file", lambda: path)
    app = _SpeechHost({"view": "playground", "provider": "kokoro"})
    screen = app.screen_under_test

    def voice_values() -> set[object]:
        selects = screen.query("#tts-voice-select").results(Select)
        return {value for select in selects for _label, value in select._options}

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(pilot, lambda: "mix:starter-grace" in voice_values())
        fresh = SavedMix(new_mix_id(), "Fresh", (MixTerm("af_bella", 1.0),), 1.0)
        assert fresh.voice_id not in voice_values()

        save_mix_store(upsert_mix(load_mix_store(), fresh), path)
        window = screen.stts_window
        assert await window.request_view("settings")
        await _wait_until(pilot, lambda: not screen.query(SpeechPlaygroundPane))
        assert await window.request_view("playground")

        await _wait_until(pilot, lambda: fresh.voice_id in voice_values())
