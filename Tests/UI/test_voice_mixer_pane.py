"""The Kokoro Voice Mixer view, mounted in a minimal app with a scratch store."""

from __future__ import annotations

import asyncio
import io
import json
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.app import App, ComposeResult
from textual.content import Content
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Input, Select, Static

from tldw_chatbook.TTS import kokoro_voice_mix_store as store_module
from tldw_chatbook.TTS.adapter_types import ProviderHealth
from tldw_chatbook.TTS.audio_output_ownership import AudioOutputOwnership
from tldw_chatbook.TTS.kokoro_voice_mix import MixTerm, starter_by_id
from tldw_chatbook.TTS.kokoro_voice_mix_store import (
    MixStore,
    SavedMix,
    load_mix_store,
    resolve_mix_voice,
)
from tldw_chatbook.TTS.legacy_catalogs import legacy_catalog
from tldw_chatbook.UI.file_output_attempt import FileOutputSurface
from tldw_chatbook.UI.Speech import voice_mixer_pane as pane_module
from tldw_chatbook.UI.Speech.voice_mixer_pane import KokoroMixUseRequested, VoiceMixerPane
from tldw_chatbook.Utils.private_paths import (
    PrivatePathError,
    PrivatePathResult,
    PrivatePathStatus,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

SPEC_DELETE_COPY = (
    "Screens already using this mix keep using it, but it leaves the voice lists. "
    "Some screens may switch to another voice the next time they open."
)


def _wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * 80)
    return buffer.getvalue()


class _Service:
    def __init__(self) -> None:
        self.requests: list[tuple[object, str]] = []
        self.catalog_error: Exception | None = None
        self.catalog = legacy_catalog("kokoro")
        self.gate: asyncio.Event | None = None
        self.body = _wav()

    async def get_catalog(self, provider_id: str, refresh: bool = False):
        assert provider_id == "kokoro"
        if self.catalog_error is not None:
            raise self.catalog_error
        return self.catalog

    async def generate_audio_stream(self, request, internal_model_id, progress_sink=None):
        self.requests.append((request, internal_model_id))
        if self.gate is not None:
            await self.gate.wait()
        yield self.body


class _Pane(VoiceMixerPane):
    """The pane, keeping each message with a control once its handlers here returned.

    The helpers below wait on this, not on ``pilot.pause()``: under load a pause
    can return before the pane has handled an event (a row rebuild takes several
    loop turns), and the test then reads the old rows.
    """

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.handled: list[Message] = []

    async def _on_message(self, message: Message) -> None:
        await super()._on_message(message)
        if message.control is not None:
            self.handled.append(message)


class _Host(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.audio_output = AudioOutputOwnership()
        self.used: list[str] = []
        self.notes: list[tuple[str, dict]] = []

    def compose(self) -> ComposeResult:
        yield _Pane(id="speech-voice-mixer-pane")

    def notify(self, message, **kwargs) -> None:  # type: ignore[override]
        self.notes.append((message, kwargs))
        super().notify(message, **kwargs)

    def on_kokoro_mix_use_requested(self, message: KokoroMixUseRequested) -> None:
        self.used.append(message.voice_id)


@pytest.fixture
def store_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "kokoro_voice_blends.json"
    monkeypatch.setattr(store_module, "kokoro_ui_blend_file", lambda: path)
    monkeypatch.setattr(
        store_module, "write_kokoro_ui_blends", lambda payload: path.write_text(json.dumps(payload))
    )
    return path


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> _Service:
    fake = _Service()

    async def get_service(*_args: object) -> _Service:
        return fake

    monkeypatch.setattr(pane_module, "get_tts_service", get_service)
    # No profile config here: the engine switch reads its default (ONNX).
    monkeypatch.setattr(pane_module, "get_cli_setting", lambda section, key, default: default)
    monkeypatch.setattr(
        pane_module,
        "speech_local_dependency_availability",
        lambda **_: SimpleNamespace(kokoro=True),
    )
    return fake


@pytest.fixture
def played(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, str]]:
    calls: list[tuple[Path, str]] = []

    async def fake_play(self, attempt, path, owner, current, *, retain_handoff=None, release=None):
        calls.append((path, owner))
        if release is not None:
            release()
        return True

    monkeypatch.setattr(FileOutputSurface, "play", fake_play)
    return calls


def _seed(path: Path, *mixes: SavedMix) -> None:
    store_module.save_mix_store(MixStore(mixes), path)


async def _until(pilot, predicate, timeout: float = 30.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError("condition never held")


async def _handled(pilot, app: App, control: Widget, message: Message) -> None:
    """Post ``message`` from ``control`` and wait until the pane has handled it."""
    pane = app.query_one(_Pane)
    control.post_message(message)
    await _until(pilot, lambda: any(m is message for m in pane.handled))


async def _drain(pane: VoiceMixerPane) -> None:
    """Return once the pane has handled every message already posted to it."""
    done = asyncio.Event()
    pane.call_later(done.set)  # queued behind them, and run after their handlers
    await asyncio.wait_for(done.wait(), 30)


def _text(app: App, selector: str) -> str:
    return str(app.query_one(selector, Static).render())


def _voices(app: App) -> list[str]:
    return [select.value for select in app.query(".voice-mixer-voice").results(Select)]


# The three helpers below post the message the widget itself would post, so the
# wait can tell it apart from any other message from the same widget.


async def _set(pilot, app: App, selector: str, value: str) -> None:
    field = app.query_one(selector, Input)
    if field.value == value:
        return  # Input posts no Changed then
    with field.prevent(Input.Changed):
        field.value = value
    await _handled(pilot, app, field, Input.Changed(field, value))


async def _choose(pilot, app: App, selector: str, value: object) -> None:
    select = app.query_one(selector, Select)
    if select.value == value:
        return  # Select posts no Changed then
    with select.prevent(Select.Changed):
        select.value = value
    await _handled(pilot, app, select, Select.Changed(select, value))


async def _press(pilot, app: App, selector: str) -> None:
    button = app.query_one(selector, Button)
    if button.disabled or not button.display:
        return  # Button.press() posts nothing then
    await _handled(pilot, app, button, Button.Pressed(button))


@pytest.mark.asyncio
async def test_add_remove_and_base_promotion_update_shares(store_file, service) -> None:
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        assert len(app.query(".voice-mixer-hint")) == 1  # An empty mix says how to start.
        await _press(pilot, app, "#voice-mixer-add")
        await _press(pilot, app, "#voice-mixer-add")
        assert len(_voices(app)) == 2
        assert [_text(app, f"#voice-mixer-share-{i}") for i in range(2)] == ["50%", "50%"]

        await _set(pilot, app, "#voice-mixer-recipe", "af_nicole+af_aoede(0.2)")
        assert _voices(app) == ["af_nicole", "af_aoede"]
        assert [_text(app, f"#voice-mixer-share-{i}") for i in range(2)] == ["83%", "17%"]

        await _press(pilot, app, "#voice-mixer-base-1")
        assert _voices(app) == ["af_aoede", "af_nicole"]
        assert _text(app, "#voice-mixer-share-0") == "17%"
        assert app.query_one("#voice-mixer-base-0", Button).label.plain == "★"

        await _press(pilot, app, "#voice-mixer-remove-0")
        assert _voices(app) == ["af_nicole"]
        assert _text(app, "#voice-mixer-share-0") == "100%"
        assert app.query_one("#voice-mixer-recipe", Input).value == "af_nicole"


@pytest.mark.asyncio
async def test_weight_buttons_and_arrow_keys_step_weight(store_file, service) -> None:
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _set(pilot, app, "#voice-mixer-recipe", "af_nicole+af_aoede(0.2)")
        recipe = app.query_one("#voice-mixer-recipe", Input)

        await _press(pilot, app, "#voice-mixer-plus-1")
        assert recipe.value == "af_nicole+af_aoede(0.25)"
        assert _text(app, "#voice-mixer-share-1") == "20%"
        await _press(pilot, app, "#voice-mixer-minus-1")
        assert recipe.value == "af_nicole+af_aoede(0.2)"
        assert _text(app, "#voice-mixer-share-1") == "17%"

        app.query_one("#voice-mixer-weight-0").focus()
        await pilot.press("left", "left")
        await _until(pilot, lambda: recipe.value == "af_nicole(0.9)+af_aoede(0.2)")
        assert _text(app, "#voice-mixer-share-0") == "82%"
        await pilot.press("right")
        await _until(pilot, lambda: recipe.value == "af_nicole(0.95)+af_aoede(0.2)")
        assert app.focused is app.query_one("#voice-mixer-weight-0")


@pytest.mark.asyncio
async def test_choosing_starter_fills_sample_line(store_file, service) -> None:
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _choose(pilot, app, "#voice-mixer-starter-select", "mix:starter-emily")
        sample = app.query_one("#voice-mixer-sample", Input).value
        assert sample == starter_by_id("mix:starter-emily").sample_text


@pytest.mark.asyncio
async def test_surprise_me_stays_in_base_language(store_file, service) -> None:
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _set(pilot, app, "#voice-mixer-recipe", "jf_alpha")
        for _ in range(3):
            await _press(pilot, app, "#voice-mixer-surprise")
            voices = _voices(app)
            assert 2 <= len(voices) <= 3
            assert all(voice.startswith("j") for voice in voices)


@pytest.mark.asyncio
async def test_recipe_paste_valid_and_invalid(store_file, service) -> None:
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _set(pilot, app, "#voice-mixer-recipe", "bf_lily+af_nicole(0.3)")
        assert _voices(app) == ["bf_lily", "af_nicole"]
        assert _text(app, "#voice-mixer-recipe-error") == ""

        await _set(pilot, app, "#voice-mixer-recipe", "af_bella+af_bella")
        assert "Duplicate voice 'af_bella'" in _text(app, "#voice-mixer-recipe-error")
        assert _voices(app) == ["bf_lily", "af_nicole"]


@pytest.mark.asyncio
async def test_save_new_then_edit_then_save(store_file, service) -> None:
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _set(pilot, app, "#voice-mixer-recipe", "af_nicole+af_aoede(0.2)")
        await _set(pilot, app, "#voice-mixer-name", "Narrator")
        await _press(pilot, app, "#voice-mixer-save-new")
        (first,) = load_mix_store().active()
        assert (first.name, first.recipe, first.speed) == ("Narrator", "af_nicole+af_aoede(0.2)", 0.9)

        await _press(pilot, app, "#voice-mixer-plus-1")
        await _press(pilot, app, "#voice-mixer-save")
        (updated,) = load_mix_store().active()
        assert (updated.id, updated.recipe) == (first.id, "af_nicole+af_aoede(0.25)")

        await _set(pilot, app, "#voice-mixer-name", "Narrator 2")
        await _press(pilot, app, "#voice-mixer-save-new")
        mixes = load_mix_store().active()
        assert len(mixes) == 2 and len({m.id for m in mixes}) == 2
        assert app.query_one("#voice-mixer-mine-select", Select).value == f"mix:{mixes[1].id}"


@pytest.mark.asyncio
async def test_save_refuses_a_mix_whose_recipe_would_not_parse(store_file, service) -> None:
    """A valid paste can rescale to a weight ``{w:g}`` writes as 1e-05."""
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _set(pilot, app, "#voice-mixer-recipe", "af_bella(100)+af_sky(0.001)")
        assert _voices(app) == ["af_bella", "af_sky"]
        await _set(pilot, app, "#voice-mixer-name", "Whisper")
        await _press(pilot, app, "#voice-mixer-save-new")
        assert "af_sky(1e-05)" in _text(app, "#voice-mixer-recipe-error")
        assert app.query(VoiceMixerPane)
    assert not store_file.exists()


@pytest.mark.asyncio
async def test_duplicate_starter_creates_copy(store_file, service) -> None:
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _choose(pilot, app, "#voice-mixer-starter-select", "mix:starter-grace")
        await _press(pilot, app, "#voice-mixer-starter-duplicate")
        await _press(pilot, app, "#voice-mixer-starter-duplicate")
        mixes = load_mix_store().active()
        assert [m.name for m in mixes] == ["Grace copy", "Grace copy (2)"]
        assert {(m.recipe, m.speed) for m in mixes} == {("af_nicole+af_aoede(0.2)", 0.9)}
        assert app.query_one("#voice-mixer-name", Input).value == "Grace copy (2)"


@pytest.mark.asyncio
async def test_save_as_new_with_taken_name_shows_error(store_file, service) -> None:
    _seed(store_file, SavedMix("aaaaaaaaaaaa", "Narrator", (MixTerm("af_bella", 1.0),), 0.9))
    before = store_file.read_bytes()
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _set(pilot, app, "#voice-mixer-recipe", "af_sky")
        await _set(pilot, app, "#voice-mixer-name", "narrator")
        await _press(pilot, app, "#voice-mixer-save-new")
        assert "A mix named 'narrator' already exists" in _text(app, "#voice-mixer-name-error")
    assert store_file.read_bytes() == before


@pytest.mark.asyncio
async def test_save_write_failure_is_shown(store_file, service, monkeypatch) -> None:
    def refuse(payload):
        raise PrivatePathError(
            PrivatePathResult(store_file, PrivatePathStatus.UNSAFE_PARENT, "unsafe_parent")
        )

    monkeypatch.setattr(store_module, "write_kokoro_ui_blends", refuse)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _set(pilot, app, "#voice-mixer-recipe", "af_sky+af_bella(0.5)")
        await _set(pilot, app, "#voice-mixer-name", "Bedtime")
        await _press(pilot, app, "#voice-mixer-save-new")
        status = _text(app, "#voice-mixer-status")
        assert "Could not save" in status and "unsafe_parent" in status
        message, kwargs = app.notes[-1]
        assert message == status and kwargs["markup"] is False and kwargs["severity"] == "error"
        pane = app.query_one(VoiceMixerPane)
        assert pane.draft.recipe == "af_sky+af_bella(0.5)" and pane.draft.mix_id is None
        assert pane.has_unsaved_editor_state() is True
    assert not store_file.exists()


@pytest.mark.asyncio
async def test_unsaved_state_tracks_draft(store_file, service) -> None:
    mix = SavedMix("bbbbbbbbbbbb", "Calm", (MixTerm("af_heart", 1.0), MixTerm("af_sky", 0.4)), 0.85)
    _seed(store_file, mix)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        pane = app.query_one(VoiceMixerPane)
        assert pane.has_unsaved_editor_state() is False
        await _choose(pilot, app, "#voice-mixer-mine-select", mix.voice_id)
        await _press(pilot, app, "#voice-mixer-mine-edit")
        assert pane.draft.recipe == "af_heart+af_sky(0.4)" and pane.draft.speed == 0.85
        assert pane.has_unsaved_editor_state() is False
        await _press(pilot, app, "#voice-mixer-minus-1")
        assert pane.has_unsaved_editor_state() is True
        await _press(pilot, app, "#voice-mixer-save")
        assert pane.has_unsaved_editor_state() is False
        assert load_mix_store().by_voice_id(mix.voice_id).recipe == "af_heart+af_sky(0.35)"


@pytest.mark.asyncio
async def test_delete_confirms_with_spec_copy_and_soft_deletes(store_file, service) -> None:
    mix = SavedMix("cccccccccccc", "Bedtime", (MixTerm("af_sky", 1.0),), 0.9)
    _seed(store_file, mix)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        mine = app.query_one("#voice-mixer-mine-select", Select)
        await _choose(pilot, app, "#voice-mixer-mine-select", mix.voice_id)
        await _press(pilot, app, "#voice-mixer-mine-delete")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
        assert app.screen.message == SPEC_DELETE_COPY
        app.screen.query_one("#confirm-button", Button).press()
        await _until(pilot, lambda: not isinstance(app.screen, ConfirmationDialog))
        await _until(pilot, mine.is_blank)
        assert app.query_one("#voice-mixer-mine-delete", Button).disabled
        assert not load_mix_store().active()
    assert resolve_mix_voice(mix.voice_id) == "af_sky"


@pytest.mark.asyncio
async def test_markup_name_round_trips_through_mixer(store_file, service) -> None:
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _set(pilot, app, "#voice-mixer-recipe", "af_sky")
        await _set(pilot, app, "#voice-mixer-name", "[b]x[/]")
        await _press(pilot, app, "#voice-mixer-save-new")
        (saved,) = load_mix_store().active()
        assert saved.name == "[b]x[/]"
        assert ("Saved mix '[b]x[/]'", {"markup": False}) in app.notes
        mine = app.query_one("#voice-mixer-mine-select", Select)
        assert mine.value == saved.voice_id
        label = mine.query_one("SelectCurrent #label", Static)
        await _until(pilot, lambda: str(label.render()) == "[b]x[/] · mix")


@pytest.mark.asyncio
async def test_preview_disabled_when_kokoro_not_ready(store_file, service, monkeypatch) -> None:
    monkeypatch.setattr(
        pane_module,
        "speech_local_dependency_availability",
        lambda **_: SimpleNamespace(kokoro=False),
    )
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        preview = app.query_one("#voice-mixer-preview", Button)
        await _until(pilot, lambda: "tldw_chatbook[local_tts]" in Content.from_markup(preview.tooltip or "").plain)
        assert preview.disabled
    assert service.requests == []

    monkeypatch.setattr(
        pane_module,
        "speech_local_dependency_availability",
        lambda **_: SimpleNamespace(kokoro=True),
    )
    service.catalog_error = RuntimeError("not bound")
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        preview = app.query_one("#voice-mixer-preview", Button)
        await _until(pilot, lambda: preview.tooltip == "The TTS service is unavailable")
        assert preview.disabled

    service.catalog_error = None
    service.catalog = SimpleNamespace(
        health=ProviderHealth(state="not_configured", fresh=True, diagnostic="Model [files] missing"),
        models=(),
    )
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        preview = app.query_one("#voice-mixer-preview", Button)
        await _until(pilot, lambda: "Model" in str(preview.tooltip))
        assert preview.disabled
        assert Content.from_markup(preview.tooltip).plain == "Model [files] missing"


@pytest.mark.asyncio
async def test_preview_probes_the_kokoro_install_itself(store_file, service, monkeypatch) -> None:
    """At a real app start nothing has filled DEPENDENCIES_AVAILABLE yet.

    The live check (2026-12-10) found Preview disabled as "isn't installed" while
    the playground beside it said Kokoro was ready: the mixer read the unprobed
    cache instead of probing, as every other Speech readiness check does.
    """
    from tldw_chatbook.UI.Lab_Modules import lab_speech_status
    from tldw_chatbook.Utils import optional_deps

    # The `service` fixture stubs this helper for every other test; put the real
    # one back so `_speech_dependency_installed` (patched below) is the probe driven.
    monkeypatch.setattr(
        pane_module,
        "speech_local_dependency_availability",
        lab_speech_status.speech_local_dependency_availability,
    )
    monkeypatch.setitem(optional_deps.DEPENDENCIES_AVAILABLE, "kokoro_onnx", False)
    monkeypatch.setattr(
        lab_speech_status, "_speech_dependency_installed", lambda name: name == "kokoro_onnx"
    )
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        preview = app.query_one("#voice-mixer-preview", Button)
        await _until(pilot, lambda: not preview.disabled)
        assert preview.tooltip == "Speak the sample line with this mix"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("use_onnx", "installed", "ready"),
    [
        (True, "kokoro_onnx", True),
        (True, "kokoro", True),  # the engine falls back to PyTorch
        (True, "nothing", False),
        (False, "kokoro", True),
        (False, "kokoro_onnx", False),  # no fallback to ONNX
    ],
)
async def test_preview_needs_the_runtime_the_engine_switch_selects(
    store_file, service, monkeypatch, use_onnx, installed, ready
) -> None:
    """ONNX needs ``kokoro_onnx`` or, as the engine's fallback, ``kokoro``; PyTorch needs ``kokoro``."""
    from tldw_chatbook.UI.Lab_Modules import lab_speech_status

    monkeypatch.setattr(pane_module, "_LOCAL_TTS_INSTALLS_KOKORO_PYTORCH", True, raising=False)
    reads: list[tuple] = []

    def setting(*args):
        reads.append(args)
        return use_onnx

    monkeypatch.setattr(pane_module, "get_cli_setting", setting)
    monkeypatch.setattr(
        pane_module,
        "speech_local_dependency_availability",
        lab_speech_status.speech_local_dependency_availability,
    )
    monkeypatch.setattr(lab_speech_status, "_speech_dependency_installed", lambda name: name == installed)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        preview = app.query_one("#voice-mixer-preview", Button)
        if ready:
            await _until(pilot, lambda: not preview.disabled)
        else:
            await _until(pilot, lambda: "tldw_chatbook[local_tts]" in Content.from_markup(preview.tooltip or "").plain)
            assert preview.disabled
    # The switch the engine reads: [app_tts] KOKORO_USE_ONNX, ONNX by default.
    assert reads == [("app_tts", "KOKORO_USE_ONNX", True)]


@pytest.mark.asyncio
async def test_preview_hint_says_select_onnx_where_local_tts_has_no_pytorch(
    store_file, service, monkeypatch
) -> None:
    """On Python 3.13+ the local_tts extra leaves out ``kokoro``, so its hint can't help."""
    from tldw_chatbook.UI.Lab_Modules import lab_speech_status

    monkeypatch.setattr(pane_module, "_LOCAL_TTS_INSTALLS_KOKORO_PYTORCH", False, raising=False)
    monkeypatch.setattr(pane_module, "get_cli_setting", lambda *_: False)
    monkeypatch.setattr(
        pane_module,
        "speech_local_dependency_availability",
        lab_speech_status.speech_local_dependency_availability,
    )
    monkeypatch.setattr(lab_speech_status, "_speech_dependency_installed", lambda name: False)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        preview = app.query_one("#voice-mixer-preview", Button)
        await _until(pilot, lambda: "select ONNX" in Content.from_markup(preview.tooltip or "").plain)
        assert preview.disabled
        hint = Content.from_markup(preview.tooltip).plain
        assert "select ONNX instead" in hint
        assert "local_tts" not in hint


@pytest.mark.asyncio
async def test_preview_plays_in_mixer_and_refuses_overlap(store_file, service, played) -> None:
    service.gate = asyncio.Event()
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        preview = app.query_one("#voice-mixer-preview", Button)
        await _until(pilot, lambda: not preview.disabled)
        await _set(pilot, app, "#voice-mixer-recipe", "af_nicole+af_aoede(0.2)")
        pane = app.query_one(VoiceMixerPane)

        preview.press()
        preview.press()
        await _until(pilot, lambda: len(service.requests) == 1)
        await _until(pilot, lambda: "already" in _text(app, "#voice-mixer-preview-status"))
        service.gate.set()
        await _until(pilot, lambda: len(played) == 1)
        await _until(pilot, lambda: _text(app, "#voice-mixer-preview-status") == "Playing preview.")

        assert len(service.requests) == 1
        request, internal_model_id = service.requests[0]
        assert request.voice == pane.draft.recipe == "af_nicole+af_aoede(0.2)"
        assert request.speed == pane.draft.speed == 0.9
        assert internal_model_id
        path, owner = played[0]
        assert owner == "Voice Mixer preview" and not path.exists()
        assert app.query(VoiceMixerPane)


@pytest.mark.asyncio
async def test_preview_synthesis_error_is_shown_inline(store_file, service, played) -> None:
    service.body = b"ID3 not a wav"
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        preview = app.query_one("#voice-mixer-preview", Button)
        await _until(pilot, lambda: not preview.disabled)
        await _set(pilot, app, "#voice-mixer-recipe", "af_sky")
        preview.press()
        await _until(pilot, lambda: "Preview failed" in _text(app, "#voice-mixer-preview-status"))
        assert "Kokoro returned audio that could not be played." in _text(
            app, "#voice-mixer-preview-status"
        )
        assert played == []


@pytest.mark.asyncio
async def test_unreadable_store_blocks_save(store_file, service) -> None:
    store_file.write_text("not json")
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        assert "can't be read" in _text(app, "#voice-mixer-status")
        await _set(pilot, app, "#voice-mixer-recipe", "af_sky")
        await _set(pilot, app, "#voice-mixer-name", "Mine")
        await _press(pilot, app, "#voice-mixer-save-new")
        assert "Could not save" in _text(app, "#voice-mixer-status")
        assert "can't be read" in _text(app, "#voice-mixer-status")
    assert store_file.read_text() == "not json"


@pytest.mark.asyncio
async def test_use_posts_message(store_file, service) -> None:
    mix = SavedMix("dddddddddddd", "Warm", (MixTerm("am_adam", 1.0),), 0.9)
    _seed(store_file, mix)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _choose(pilot, app, "#voice-mixer-mine-select", mix.voice_id)
        await _press(pilot, app, "#voice-mixer-mine-use")
        await _choose(pilot, app, "#voice-mixer-starter-select", "mix:starter-grace")
        await _press(pilot, app, "#voice-mixer-starter-use")
        assert app.used == [mix.voice_id, "mix:starter-grace"]


@pytest.mark.asyncio
async def test_stale_row_events_from_a_rebuilt_row_change_nothing(store_file, service) -> None:
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        await _set(pilot, app, "#voice-mixer-recipe", "af_nicole+af_aoede(0.2)+bm_lewis(0.5)")
        pane = app.query_one(VoiceMixerPane)
        stale = [
            Button.Pressed(app.query_one(f"#voice-mixer-{name}-2", Button))
            for name in ("minus", "plus", "base", "remove")
        ]
        stale_bar = app.query_one("#voice-mixer-weight-2", pane_module.WeightBar)
        stale_select = app.query_one("#voice-mixer-voice-2", Select)
        await _press(pilot, app, "#voice-mixer-remove-2")  # rebuilds rows 0-1
        before = pane.draft
        assert before.recipe == "af_nicole+af_aoede(0.2)"

        for message in stale:
            pane.post_message(message)
        pane.post_message(pane_module.WeightBar.Stepped(stale_bar, 1))
        pane.post_message(Select.Changed(stale_select, "am_adam"))
        await _drain(pane)
        assert pane.draft == before


@pytest.mark.asyncio
async def test_preview_never_plays_over_another_screen(store_file, service, played) -> None:
    from textual.screen import Screen

    service.gate = asyncio.Event()
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        preview = app.query_one("#voice-mixer-preview", Button)
        await _until(pilot, lambda: not preview.disabled)
        await _set(pilot, app, "#voice-mixer-recipe", "af_sky")
        pane = app.query_one(VoiceMixerPane)
        preview.press()
        await _until(pilot, lambda: len(service.requests) == 1)
        await app.push_screen(Screen())
        service.gate.set()
        await _until(pilot, lambda: not pane._preview_running)
        assert played == []
        status = pane.query_one("#voice-mixer-preview-status", Static)
        assert str(status.render()) == "The preview could not be played."


@pytest.mark.asyncio
async def test_preview_temp_file_is_removed_when_its_write_fails(
    store_file, service, played, tmp_path, monkeypatch
) -> None:
    import tempfile

    real = tempfile.NamedTemporaryFile
    sample_dir = tmp_path / "samples"
    sample_dir.mkdir()

    class _FullDisk:
        def __init__(self, handle) -> None:
            self._handle = handle
            self.name = handle.name

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> bool:
            self._handle.close()
            return False

        def write(self, data) -> int:
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(
        pane_module,
        "tempfile",
        SimpleNamespace(NamedTemporaryFile=lambda **kw: _FullDisk(real(dir=sample_dir, **kw))),
    )
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        preview = app.query_one("#voice-mixer-preview", Button)
        await _until(pilot, lambda: not preview.disabled)
        await _set(pilot, app, "#voice-mixer-recipe", "af_sky")
        preview.press()
        await _until(
            pilot,
            lambda: _text(app, "#voice-mixer-preview-status") == "The preview could not be played.",
        )
    assert played == []
    assert list(sample_dir.iterdir()) == []


async def _open_saved(pilot, app: App, mix: SavedMix) -> None:
    await _choose(pilot, app, "#voice-mixer-mine-select", mix.voice_id)
    await _press(pilot, app, "#voice-mixer-mine-edit")


@pytest.mark.asyncio
async def test_edit_over_unsaved_changes_asks_first(store_file, service) -> None:
    mix = SavedMix("eeeeeeeeeeee", "Calm", (MixTerm("af_heart", 1.0),), 0.85)
    _seed(store_file, mix)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        pane = app.query_one(VoiceMixerPane)
        await _set(pilot, app, "#voice-mixer-recipe", "af_sky+af_bella(0.5)")
        dirty = pane.draft
        assert pane.has_unsaved_editor_state()

        await _open_saved(pilot, app, mix)
        await _until(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
        assert app.screen.title == "Discard unsaved changes?"
        app.screen.query_one("#cancel-button", Button).press()
        await _until(pilot, lambda: not isinstance(app.screen, ConfirmationDialog))
        await pilot.pause()
        assert pane.draft == dirty

        await _press(pilot, app, "#voice-mixer-starter-duplicate")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
        app.screen.query_one("#cancel-button", Button).press()
        await _until(pilot, lambda: not isinstance(app.screen, ConfirmationDialog))
        await pilot.pause()
        assert pane.draft == dirty
        assert [m.name for m in load_mix_store().active()] == ["Calm"]

        await _press(pilot, app, "#voice-mixer-mine-edit")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
        app.screen.query_one("#confirm-button", Button).press()
        await _until(pilot, lambda: pane.draft.recipe == "af_heart")
        assert pane.has_unsaved_editor_state() is False


@pytest.mark.asyncio
async def test_a_voice_change_its_select_no_longer_holds_is_ignored(store_file, service) -> None:
    """A rebuilt row posts Changed from mount; an edit can set its select before it lands."""
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        pane = app.query_one(VoiceMixerPane)
        await _set(pilot, app, "#voice-mixer-recipe", "af_sky+af_bella(0.5)")
        await _until(pilot, lambda: _voices(app) == ["af_sky", "af_bella"])
        before = pane.draft
        select = app.query_one("#voice-mixer-voice-0", Select)
        pane.post_message(Select.Changed(select, "am_adam"))  # the select holds af_sky
        await _drain(pane)
        assert pane.draft == before
        assert _voices(app) == ["af_sky", "af_bella"]


@pytest.mark.asyncio
async def test_edit_and_duplicate_read_the_store_after_the_discard_prompt(store_file, service) -> None:
    """The draft is built once the user agrees, from the file as it is then."""
    mix = SavedMix("abababababab", "Calm", (MixTerm("af_heart", 1.0),), 0.85)
    _seed(store_file, mix)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        pane = app.query_one(VoiceMixerPane)
        await _set(pilot, app, "#voice-mixer-recipe", "af_sky+af_bella(0.5)")
        await _open_saved(pilot, app, mix)
        await _until(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
        edited = replace(mix, terms=(MixTerm("am_adam", 1.0),), speed=1.1)
        _seed(store_file, edited)  # another app instance saves the mix meanwhile
        app.screen.query_one("#confirm-button", Button).press()
        await _until(pilot, lambda: pane.draft.recipe == "am_adam")
        assert (pane.draft.speed, pane.draft.mix_id) == (1.1, mix.id)

        await _set(pilot, app, "#voice-mixer-recipe", "af_sky")
        await _press(pilot, app, "#voice-mixer-starter-duplicate")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
        copy = SavedMix("cdcdcdcdcdcd", "Grace copy", (MixTerm("af_sky", 1.0),), 0.9)
        _seed(store_file, edited, copy)
        app.screen.query_one("#confirm-button", Button).press()
        await _until(pilot, lambda: pane.draft.name == "Grace copy (2)")
        assert [m.name for m in load_mix_store().active()] == ["Calm", "Grace copy", "Grace copy (2)"]


@pytest.mark.asyncio
async def test_saving_a_mix_another_instance_deleted_saves_a_new_mix(store_file, service) -> None:
    mix = SavedMix("efefefefefef", "Calm", (MixTerm("af_heart", 1.0),), 0.85)
    _seed(store_file, mix)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        pane = app.query_one(VoiceMixerPane)
        await _open_saved(pilot, app, mix)
        await _press(pilot, app, "#voice-mixer-minus-0")
        _seed(store_file, replace(mix, deleted=True))  # deleted by another app instance
        await _press(pilot, app, "#voice-mixer-save")
        store = load_mix_store()
        (saved,) = store.active()
        assert saved.id != mix.id
        assert (saved.name, saved.recipe, saved.speed) == ("Calm", "af_heart(0.95)", 0.85)
        assert store.by_voice_id(mix.voice_id).deleted
        assert app.query_one("#voice-mixer-mine-select", Select).value == saved.voice_id
        assert pane.draft.mix_id == saved.id
        assert pane.has_unsaved_editor_state() is False


@pytest.mark.asyncio
async def test_edit_with_a_clean_editor_loads_at_once(store_file, service) -> None:
    mix = SavedMix("ffffffffffff", "Calm", (MixTerm("af_heart", 1.0),), 0.85)
    _seed(store_file, mix)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        pane = app.query_one(VoiceMixerPane)
        assert not pane.has_unsaved_editor_state()
        await _open_saved(pilot, app, mix)
        assert not isinstance(app.screen, ConfirmationDialog)
        assert (pane.draft.recipe, pane.draft.mix_id) == ("af_heart", mix.id)


@pytest.mark.asyncio
async def test_deleting_the_loaded_mix_leaves_a_clean_empty_editor(store_file, service) -> None:
    mix = SavedMix("abcabcabcabc", "Calm", (MixTerm("af_heart", 1.0),), 0.85)
    _seed(store_file, mix)
    app = _Host()
    async with app.run_test(size=(160, 50)) as pilot:
        pane = app.query_one(VoiceMixerPane)
        await _open_saved(pilot, app, mix)
        await _press(pilot, app, "#voice-mixer-minus-0")
        assert pane.has_unsaved_editor_state()
        await _press(pilot, app, "#voice-mixer-mine-delete")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
        app.screen.query_one("#confirm-button", Button).press()
        await _until(pilot, lambda: not pane.draft.terms)
        assert pane.has_unsaved_editor_state() is False
        assert pane.draft.mix_id is None
        assert app.query_one("#voice-mixer-name", Input).value == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ("removed", "app exits"))
async def test_a_mixer_going_away_while_it_mounts_does_not_raise(
    store_file, service, monkeypatch, ending
) -> None:
    """TASK-48547: Textual then mounts no children but still sends `Mount`."""
    composing, gate = asyncio.Event(), asyncio.Event()
    real_compose = VoiceMixerPane._compose

    async def held_compose(pane) -> None:
        composing.set()
        await gate.wait()
        await real_compose(pane)

    app = App()
    async with app.run_test() as pilot:
        monkeypatch.setattr(VoiceMixerPane, "_compose", held_compose)
        pane = VoiceMixerPane()
        mounting = app.screen.mount(pane)
        await composing.wait()
        try:
            if ending == "removed":
                removal = pane.remove()
                gate.set()
                await removal
            else:
                app._exit = True  # What App.exit and TldwCli._shutdown set.
                gate.set()
                await mounting
                assert not pane._pruning and not pane._closing, "exit alone"
            await pilot.pause()
            assert not pane.children
            assert app._exception is None
        finally:
            app._exit = False  # Let run_test's own teardown run as usual.
