"""TASK-34100.13 (voice-speech-15, voice-speech-12): the Speech step's engine
choice and its choice-then-action Parakeet layout.

The step offered only a 633 MiB Parakeet download, a model folder or a GGUF,
with the actions above the choices they depend on and jargon throughout. It
now opens with an engine choice built from what this machine has ("No
dictation for now" preselected, writing nothing), and the Parakeet path reads
choice-then-action with the expert options under Advanced.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from textual.app import ComposeResult
from textual.widgets import Button, Collapsible, RadioButton, Select, Static

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.Model_Artifacts.dependency_repair import DependencyState
from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state
from tldw_chatbook.UI.Wizards import first_run_speech_engine as engines
from tldw_chatbook.UI.Wizards.BaseWizard import WizardStepConfig
from tldw_chatbook.UI.Wizards.first_run_speech_step import SpeechSetupStep

pytestmark = pytest.mark.bootstrap_profile

_BUNDLE = str(
    Path(__file__).resolve().parents[2] / "tldw_chatbook/css/tldw_cli_modular.tcss"
)

FACTS = engines.EngineFacts(
    installed_engine="parakeet-mlx", openai_key=True, parakeet_mib=633
)


class _FakeService:
    def get_installed(self, ref):
        return None

    def list_installed(self, kind=None):
        return []


class _Host(ConsolidatedCSSApp):
    CSS_PATH = _BUNDLE

    def __init__(self, step) -> None:
        super().__init__()
        self._step = step

    def compose(self) -> ComposeResult:
        yield self._step


def _step(*, facts=FACTS, engine=None, runtime=True, app_config=None):
    wizard = SimpleNamespace(
        app_instance=MagicMock(app_config=app_config or {}),
        commit_config=AsyncMock(return_value=True),
        rerun=False,
    )
    step = SpeechSetupStep(
        wizard=wizard,
        config=WizardStepConfig(id="speech", title="Speech", step_number=6),
        service_factory=_FakeService,
        runtime_installed=lambda: runtime,
        engine=engine,
        engine_facts=facts,
    )
    return wizard, step


def _labels(step) -> list[str]:
    return [str(b.label) for b in step.query("#setup-speech-engine RadioButton")]


# -- AC#8: the engine choice ---------------------------------------------------


@pytest.mark.asyncio
async def test_engine_choice_is_built_from_what_is_detected() -> None:
    _wizard, step = _step()
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        labels = _labels(step)
        pressed = [
            b.id for b in step.query("#setup-speech-engine RadioButton") if b.value
        ]
        parakeet_shown = step.query_one("#setup-speech-parakeet").display
    assert labels == [
        "No dictation for now",
        "Already available — Parakeet MLX (installed)",
        "On this computer — Parakeet (633 MiB download)",
        "Cloud — OpenAI Whisper (audio is sent to OpenAI)",
    ]
    assert pressed == ["setup-speech-engine-none"]
    assert parakeet_shown is False


@pytest.mark.asyncio
async def test_no_cloud_row_without_an_openai_key_and_no_installed_row_without_an_engine() -> None:
    _wizard, step = _step(facts=engines.EngineFacts(parakeet_mib=633))
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        labels = _labels(step)
    assert labels == [
        "No dictation for now",
        "On this computer — Parakeet (633 MiB download)",
    ]


@pytest.mark.asyncio
async def test_no_dictation_for_now_writes_nothing() -> None:
    wizard, step = _step()
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        ok, error = await step.commit()
    assert (ok, error) == (True, "")
    wizard.commit_config.assert_not_awaited()


@pytest.mark.asyncio
async def test_already_available_writes_the_engine_and_its_own_model_on_next() -> None:
    wizard, step = _step(
        app_config={
            "transcription": {
                "default_provider": "faster-whisper",
                "default_model": "distil-large-v3",
            }
        }
    )
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        step.query_one("#setup-speech-engine-installed", RadioButton).value = True
        await pilot.pause()
        wizard.commit_config.assert_not_awaited()  # only on Next
        ok, _ = await step.commit()
    assert ok
    assert wizard.commit_config.await_args.args[0] == {
        "transcription": {
            "default_provider": "parakeet-mlx",
            "default_model": "mlx-community/parakeet-tdt-0.6b-v2",
        }
    }


@pytest.mark.asyncio
async def test_cloud_whisper_points_remote_whisper_at_openai_without_a_key_copy() -> None:
    wizard, step = _step()
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        step.query_one("#setup-speech-engine-cloud", RadioButton).value = True
        await pilot.pause()
        detail = str(step.query_one("#setup-speech-engine-detail", Static).render())
        ok, _ = await step.commit()
    assert ok
    committed = wizard.commit_config.await_args.args[0]
    # No key is copied; naming no variable stops the service reading
    # REMOTE_WHISPER_API_KEY in place of the OpenAI key (Qodo review 2026-11-05).
    assert committed == {
        "transcription": {"default_provider": "remote-whisper", "default_model": "whisper-1"},
        "transcription.remote_whisper": {
            "enabled": True,
            "api_endpoint": "https://api.openai.com/v1/audio/transcriptions",
            "model": "whisper-1",
            "api_key_env_var": "",
        },
    }
    assert wizard_state.commit_sections_allowed(committed)
    assert "api_key" not in committed["transcription.remote_whisper"]
    assert "Live dictation in Console stays on this computer" in detail


def test_a_rerun_with_cloud_saved_starts_on_cloud_and_writes_nothing_unchanged() -> None:
    # The table as the Cloud choice saves it.
    transcription = {
        "default_provider": "remote-whisper",
        "default_model": "whisper-1",
        "remote_whisper": {
            "enabled": True,
            "api_endpoint": engines.OPENAI_TRANSCRIPTIONS_URL,
            "api_key_env_var": "",
        },
    }
    assert engines.saved_engine(transcription, FACTS) == engines.ENGINE_CLOUD
    assert (
        engines.build_engine_commit(
            engines.ENGINE_CLOUD, facts=FACTS, transcription=transcription
        )
        == {}
    )
    # The shipped template default is not a choice the user made.
    assert (
        engines.saved_engine({"default_provider": "parakeet-mlx"}, FACTS)
        == engines.ENGINE_NONE
    )


def test_faster_whisper_writes_the_shipped_template_model() -> None:
    """Dev's TASK-32755.4 made ``base`` the shipped ``[transcription]`` model
    (it is also TranscriptionService's own faster-whisper fallback). Picking
    "Already available -- faster-whisper" on a fresh profile leaves
    [transcription] alone (TASK-45163: it names the engine for dictation,
    which an installed Parakeet would otherwise replace), and from another engine writes that same model, never the larger
    ``distil-large-v3`` the old template named."""
    import tomllib

    from tldw_chatbook import config as config_module

    shipped = tomllib.loads(config_module.CONFIG_TOML_CONTENT)["transcription"]
    facts = engines.EngineFacts(installed_engine="faster-whisper", parakeet_mib=633)
    fresh = {"default_provider": "faster-whisper", "default_model": shipped["default_model"]}
    assert (
        engines.build_engine_commit(
            engines.ENGINE_INSTALLED, facts=facts, transcription=fresh
        )
        == {"dictation": {"provider": "faster-whisper"}}
    )
    assert engines.build_engine_commit(
        engines.ENGINE_INSTALLED,
        facts=facts,
        transcription={"default_provider": "remote-whisper", "default_model": "whisper-1"},
    ) == {
        "transcription": {
            "default_provider": "faster-whisper",
            "default_model": shipped["default_model"],
        },
        "dictation": {"provider": "faster-whisper"},
    }


def test_installed_engine_follows_console_dictations_resolver() -> None:
    installed = ("parakeet-onnx", "parakeet-mlx", "faster-whisper")
    assert engines.pick_installed_engine("faster-whisper", installed) == "faster-whisper"
    assert engines.pick_installed_engine("remote-whisper", installed) == "parakeet-mlx"
    assert engines.pick_installed_engine("", ("parakeet-onnx",)) == ""


@pytest.mark.parametrize(
    ("app_config", "environ", "expected"),
    [
        ({"api_settings": {"openai": {"api_key": "sk-real-looking-key"}}}, {}, True),
        ({"api_settings": {"openai": {"api_key": "<API_KEY_HERE>"}}}, {}, False),
        ({}, {"OPENAI_API_KEY": "sk-env-key"}, True),
        ({}, {}, False),
    ],
)
def test_openai_key_detection_never_counts_a_placeholder(app_config, environ, expected) -> None:
    assert engines.openai_key_configured(app_config, environ) is expected


async def _speech_in_wizard(pilot, wizard, monkeypatch):
    """The Speech step shown in the real wizard frame, its on-show check settled."""
    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import SetupWizardContainer

    await pilot.pause(0.3)
    container = wizard.query_one(SetupWizardContainer)
    container.select_track(wizard_state.TRACK_FULL)
    container.show_step(container._step_index_for_id(wizard_state.STEP_SPEECH))
    step = wizard.query_one(SpeechSetupStep)
    step._runtime_installed = lambda: True
    for _ in range(80):
        await pilot.pause(0.05)
        if step._loaded and not step._loading:
            break
    await pilot.pause()
    return step


def _wizard_with_facts(monkeypatch):
    from tldw_chatbook.UI.Wizards import first_run_speech_step as speech_module
    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import FirstRunSetupWizard

    monkeypatch.setattr(speech_module.engines, "detect_engine_facts", lambda *a, **k: FACTS)
    monkeypatch.setattr(speech_module, "parakeet_v2_managed_service", _FakeService)
    app_instance = MagicMock()
    app_instance.app_config = {}
    return FirstRunSetupWizard(app_instance)


@pytest.mark.asyncio
async def test_each_down_press_moves_to_the_next_engine(monkeypatch) -> None:
    """Review F7 (TASK-34100.13): an engine change rebuilt the whole step, and
    the new radio's highlight sat on the first row, so every second Down
    press re-selected the engine already chosen. A change no longer rebuilds
    the radio."""
    wizard = _wizard_with_facts(monkeypatch)
    async with _WizardHost(wizard).run_test(size=(120, 40)) as pilot:
        step = await _speech_in_wizard(pilot, wizard, monkeypatch)
        engine = step.query_one("#setup-speech-engine")
        engine.focus()
        await pilot.pause()
        seen = []
        for _ in range(3):
            await pilot.press("down")
            await pilot.pause()
            seen.append(step._engine)
        same_radio = step.query_one("#setup-speech-engine") is engine
    assert seen == [
        engines.ENGINE_INSTALLED,
        engines.ENGINE_PARAKEET,
        engines.ENGINE_CLOUD,
    ]
    assert same_radio


@pytest.mark.asyncio
async def test_arriving_at_speech_leaves_the_keyboard_on_the_engine_choice(
    monkeypatch,
) -> None:
    """Live (TASK-34100.13 resume): reaching Speech with Next, Down and Space
    did nothing until the radio was clicked. The wizard focused the engine
    radio, then the step's first-show reload rebuilt it and the focus went
    with the old widget."""
    wizard = _wizard_with_facts(monkeypatch)
    async with _WizardHost(wizard).run_test(size=(120, 40)) as pilot:
        step = await _speech_in_wizard(pilot, wizard, monkeypatch)
        focused = wizard.app.focused
        engine = step.query_one("#setup-speech-engine")
        on_engine = focused is not None and engine in focused.ancestors_with_self
        await pilot.press("down")
        await pilot.pause()
        chosen = step._engine
    assert on_engine, f"focus is on {focused!r}"
    assert chosen == engines.ENGINE_INSTALLED


@pytest.mark.asyncio
async def test_after_arrival_a_rebuild_leaves_the_keyboard_where_the_user_put_it(
    monkeypatch,
) -> None:
    """The arrival hand-back happens once. A step that arrived while the
    keyboard was still on Next gets the engine radio on its first rebuild;
    once the user moves to Next, a later rebuild (an install, a reload) must
    not pull the keyboard back into the step."""
    wizard = _wizard_with_facts(monkeypatch)
    async with _WizardHost(wizard).run_test(size=(120, 40)) as pilot:
        step = await _speech_in_wizard(pilot, wizard, monkeypatch)
        next_button = wizard.query_one("#wizard-next")
        step._arriving = True  # arrived; the wizard's focus call has not landed
        next_button.focus()
        await pilot.pause()
        await step.recompose()
        await pilot.pause()
        handed_back = wizard.app.focused
        engine = step.query_one("#setup-speech-engine")
        on_engine = handed_back is not None and engine in handed_back.ancestors_with_self
        next_button.focus()  # the user tabs on to Next
        await pilot.pause()
        await step.recompose()
        await pilot.pause()
        after = wizard.app.focused
    assert on_engine, f"arrival left the focus on {handed_back!r}"
    assert after is next_button, f"focus moved to {after!r}"


@pytest.mark.asyncio
async def test_a_rebuilt_engine_radio_keeps_its_highlight_on_the_choice(
    monkeypatch,
) -> None:
    """The step still rebuilds for its own lifecycle (an install, a reload);
    the engine radio's highlight then stays on the chosen engine."""
    wizard = _wizard_with_facts(monkeypatch)
    async with _WizardHost(wizard).run_test(size=(120, 40)) as pilot:
        step = await _speech_in_wizard(pilot, wizard, monkeypatch)
        step._engine = engines.ENGINE_CLOUD
        await step.recompose()
        await pilot.pause()
        radio = step.query_one("#setup-speech-engine")
        highlighted, pressed = radio._selected, radio.pressed_index
    assert pressed == 3
    assert highlighted == pressed


@pytest.mark.asyncio
async def test_the_engine_choice_is_locked_while_a_disk_model_is_checked(
    monkeypatch,
) -> None:
    """Review F7: switching away mid-"Use model from disk…" hid the Cancel
    button, and Next on another engine skipped the busy guard."""
    wizard = _wizard_with_facts(monkeypatch)
    async with _WizardHost(wizard).run_test(size=(120, 40)) as pilot:
        step = await _speech_in_wizard(pilot, wizard, monkeypatch)
        step._engine = engines.ENGINE_PARAKEET
        step._external_busy = True
        await step.recompose()
        await pilot.pause()
        locked = step.query_one("#setup-speech-engine").disabled
        step._engine = engines.ENGINE_NONE  # however it got there
        result = await step.commit()
        step._external_busy = False
    assert locked is True
    assert result == (False, "Wait for external model verification to finish.")


# -- AC#9: choice, then action ---------------------------------------------------


async def _parakeet_step(pilot, step) -> None:
    step.query_one("#setup-speech-engine-parakeet", RadioButton).value = True
    # The engine change shows the Parakeet block in place; the installed-state
    # check may still rebuild the step once; wait for the settled tree.
    for _ in range(60):
        await pilot.pause(0.05)
        installs = list(step.query("#setup-speech-install"))
        if installs and installs[0].region.height and not step._loading:
            break


class _WizardHost(ConsolidatedCSSApp):
    CSS_PATH = _BUNDLE

    def __init__(self, wizard) -> None:
        super().__init__()
        self._wizard = wizard

    def compose(self) -> ComposeResult:
        yield from ()

    async def on_mount(self) -> None:
        self.push_screen(self._wizard)


@pytest.mark.parametrize("size", [(120, 40)])
@pytest.mark.asyncio
async def test_parakeet_path_reads_choice_then_action(monkeypatch, size) -> None:
    """In the real wizard frame: choice first, the primary action on screen."""
    from tldw_chatbook.UI.Wizards import first_run_speech_step as speech_module
    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import (
        FirstRunSetupWizard,
        SetupWizardContainer,
    )

    monkeypatch.setattr(speech_module.engines, "detect_engine_facts", lambda *a, **k: FACTS)
    monkeypatch.setattr(speech_module, "parakeet_v2_managed_service", _FakeService)
    app_instance = MagicMock()
    app_instance.app_config = {}
    wizard = FirstRunSetupWizard(app_instance)
    app = _WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.3)
        container = wizard.query_one(SetupWizardContainer)
        container.select_track(wizard_state.TRACK_FULL)
        container.show_step(container._step_index_for_id(wizard_state.STEP_SPEECH))
        step = wizard.query_one(SpeechSetupStep)
        await pilot.pause(0.2)
        step._runtime_installed = lambda: True
        step.refresh(recompose=True)  # it was built for a missing runtime
        await pilot.pause(0.2)
        await _parakeet_step(pilot, step)
        card = str(step.query_one("#setup-speech-recommendation", Static).render())
        language = step.query_one("#setup-speech-language", Select)
        install = step.query_one("#setup-speech-install", Button)
        advanced = step.query_one("#setup-speech-advanced", Collapsible)
        inside = {w.id for w in advanced.query("*") if w.id}
        precision_labels = [
            str(b.label) for b in step.query("#setup-speech-precision-choice RadioButton")
        ]
        language_region, install_region = language.region, install.region
        viewport = step.region
    assert card.startswith("Recommended: Parakeet v2")
    assert "Selected:" not in card
    assert "633 MiB" in card
    assert 0 < language_region.height <= 3, "Language must be one row, not a list"
    assert language_region.y < install_region.y
    assert install_region.height > 0
    assert viewport.contains_region(install_region), (
        f"Review and install… is not visible at {size}: {install_region} vs {viewport}"
    )
    assert advanced.collapsed is True
    assert {
        "setup-speech-precision-choice",
        "setup-speech-use-from-disk",
        "setup-speech-choose-transcribe-cpp-gguf",
    } <= inside
    assert precision_labels[0].startswith("Smaller — recommended")
    assert any(label.startswith("Full precision, larger") for label in precision_labels)


@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
@pytest.mark.asyncio
async def test_every_parakeet_control_scrolls_into_view_with_advanced_open(
    monkeypatch, size
) -> None:
    """Review V1 (TASK-34100.13): the Parakeet block was a bare Vertical (1fr),
    so it was sized to the leftover viewport, not its content: the step
    under-reported its height and could not scroll. At 120x40 with Advanced
    open, Precision and both disk options were cut off; at 80x24 even
    "Review and install…" could not be reached."""
    wizard = _wizard_with_facts(monkeypatch)
    async with _WizardHost(wizard).run_test(size=size) as pilot:
        step = await _speech_in_wizard(pilot, wizard, monkeypatch)
        await _parakeet_step(pilot, step)
        step.query_one("#setup-speech-advanced", Collapsible).collapsed = False
        for _ in range(20):
            await pilot.pause(0.05)
        unreachable = []
        for selector in (
            "#setup-speech-language",
            "#setup-speech-install",
            "#setup-speech-precision-choice",
            "#setup-speech-use-from-disk",
            "#setup-speech-choose-transcribe-cpp-gguf",
        ):
            widget = step.query_one(selector)
            step.scroll_to_widget(widget, animate=False, immediate=True)
            await pilot.pause()
            await pilot.pause()
            region, viewport = widget.region, step.region
            if not region.height or not viewport.contains_region(region):
                unreachable.append(f"{selector} {region} vs {viewport}")
    assert unreachable == [], f"out of reach at {size}: {unreachable}"


@pytest.mark.asyncio
async def test_runtime_missing_copy_names_the_extras_package_with_a_copy_action() -> None:
    _wizard, step = _step(runtime=False)
    app = _Host(step)
    copied: list[str] = []
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _parakeet_step(pilot, step)
        status = str(step.query_one("#setup-speech-status", Static).render())
        text = "\n".join(str(s.render()) for s in step.query(Static))
        app.copy_to_clipboard = copied.append  # type: ignore[method-assign]
        step.query_one("#setup-speech-copy-extras", Button).press()
        await pilot.pause()
    assert status == engines.RUNTIME_MISSING_COPY
    assert engines.PARAKEET_EXTRAS_PACKAGE in text
    assert "pip" not in text.lower()
    assert "==" not in text
    assert copied == [engines.PARAKEET_EXTRAS_PACKAGE]


def _real_config(tmp_path, monkeypatch, toml_text: str, environ: dict) -> dict:
    """Point the real loader at a scratch TOML (no stand-in for its reads)."""
    from Tests.Backup_Recovery.config_test_support import install_config_source

    for name in ("OPENAI_API_KEY", "MY_OPENAI"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    config_path = tmp_path / "speech-cloud-config.toml"
    config_path.write_text(toml_text, encoding="utf-8")
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    fresh = install_config_source(monkeypatch)
    fresh.load_cli_config_and_ensure_existence(force_reload=True)
    return fresh.load_settings(force_reload=True)


_PROVIDER_KEY = '[api_settings.openai]\napi_key = "sk-provider-key"\n'


def test_remote_whisper_reuses_the_openai_provider_key_only_for_openai(
    tmp_path, monkeypatch
) -> None:
    from tldw_chatbook.Local_Ingestion import transcription_service as ts

    _real_config(tmp_path, monkeypatch, _PROVIDER_KEY, {})
    assert ts._openai_key_for_endpoint(engines.OPENAI_TRANSCRIPTIONS_URL) == "sk-provider-key"
    assert ts._openai_key_for_endpoint("http://localhost:8000/v1/audio/transcriptions") == ""


def test_remote_whisper_never_sends_the_key_over_plain_http(tmp_path, monkeypatch) -> None:
    """Review F6 (TASK-34100.13): a hand-set http://api.openai.com endpoint got
    the bearer key in clear text; the host check did not require https."""
    from tldw_chatbook.Local_Ingestion import transcription_service as ts

    _real_config(tmp_path, monkeypatch, _PROVIDER_KEY, {})
    assert ts._openai_key_for_endpoint("http://api.openai.com/v1/audio/transcriptions") == ""


# -- the Summary row reads what the engine choice wrote ---------------------------


def _speech_row(config, **kwargs):
    rows = {
        row.label: row
        for row in wizard_state.build_summary_rows(
            config, {}, rag_deps_installed=True, **kwargs
        )
    }
    return rows["Speech transcription"]


def test_summary_names_cloud_whisper_after_the_cloud_choice() -> None:
    row = _speech_row(
        {
            "transcription": {
                "default_provider": "remote-whisper",
                "default_model": "whisper-1",
                "remote_whisper": {
                    "enabled": True,
                    "api_endpoint": engines.OPENAI_TRANSCRIPTIONS_URL,
                },
            },
            "api_settings": {"openai": {"api_key": "sk-provider-key"}},
        }
    )
    assert row.state == wizard_state.ROW_CONFIGURED
    assert row.detail == "OpenAI Whisper (cloud; for audio and video files)"


def test_summary_names_an_installed_local_engine_honestly() -> None:
    config = {"transcription": {"default_provider": "parakeet-mlx"}}
    row = _speech_row(config, installed_stt=("parakeet-mlx",))
    assert row.state == wizard_state.ROW_DEFAULT
    assert row.detail == "Parakeet MLX on this computer"
    missing = _speech_row(config, installed_stt=())
    assert missing.detail == "not set up (optional)"


@pytest.mark.asyncio
async def test_a_key_saved_on_connect_this_run_adds_the_cloud_row_on_show(monkeypatch) -> None:
    """Live: the step is built before Connect saves a key; showing it re-detects."""
    wizard = SimpleNamespace(
        app_instance=MagicMock(app_config={}),
        commit_config=AsyncMock(return_value=True),
        rerun=False,
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    step = SpeechSetupStep(
        wizard=wizard,
        config=WizardStepConfig(id="speech", title="Speech", step_number=6),
        service_factory=_FakeService,
        runtime_installed=lambda: True,
    )
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert not any("Cloud" in label for label in _labels(step))
        # Connect saves the key and mirrors it into app_config.
        wizard.app_instance.app_config["api_settings"] = {
            "openai": {"api_key": "sk-saved-on-connect"}
        }
        step.on_show()
        for _ in range(20):
            await pilot.pause(0.05)
            if any("Cloud" in label for label in _labels(step)):
                break
        labels = _labels(step)
    assert "Cloud — OpenAI Whisper (audio is sent to OpenAI)" in labels


# -- review v5r1 R1: a self-hosted Whisper server is not "Cloud — OpenAI" ------

SELF_HOSTED = {
    "default_provider": "remote-whisper",
    "default_model": "large-v3",
    "remote_whisper": {
        "enabled": True,
        "api_endpoint": "http://whisper.lan:9000/v1/audio/transcriptions",
        "api_key": "selfhosted-secret",
    },
}


def test_a_self_hosted_remote_whisper_is_not_the_cloud_choice() -> None:
    """Review R1 (TASK-34100.13): any enabled remote-whisper counted as the
    Cloud choice, so an untouched re-run's Next repointed a self-hosted
    server at api.openai.com -- with that server's own key as the bearer."""
    assert engines.saved_engine(SELF_HOSTED, FACTS) == engines.ENGINE_NONE
    facts = engines.detect_engine_facts({"transcription": SELF_HOSTED}, environ={})
    assert facts.kept_remote == "whisper.lan"


@pytest.mark.asyncio
async def test_an_untouched_rerun_over_a_self_hosted_server_writes_nothing() -> None:
    from dataclasses import replace

    facts = replace(FACTS, kept_remote="whisper.lan")
    wizard, step = _step(facts=facts, app_config={"transcription": SELF_HOSTED})
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        pressed = [
            b.id for b in step.query("#setup-speech-engine RadioButton") if b.value
        ]
        detail = str(step.query_one("#setup-speech-engine-detail", Static).render())
        ok, error = await step.commit()
    assert pressed == ["setup-speech-engine-none"]
    assert "whisper.lan" in detail and "Nothing is changed" in detail
    assert (ok, error) == (True, "")
    wizard.commit_config.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_untouched_rerun_over_cloud_with_its_own_model_writes_nothing() -> None:
    """Only a choice made this run writes [transcription] (AC#8): a saved
    OpenAI endpoint with a model of the user's own is not reset to whisper-1
    by a Next that never touched the step."""
    transcription = {
        "default_provider": "remote-whisper",
        "default_model": "gpt-4o-transcribe",
        "remote_whisper": {
            "enabled": True,
            "api_endpoint": engines.OPENAI_TRANSCRIPTIONS_URL,
        },
    }
    wizard, step = _step(app_config={"transcription": transcription})
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        pressed = [
            b.id for b in step.query("#setup-speech-engine RadioButton") if b.value
        ]
        ok, _ = await step.commit()
    assert pressed == ["setup-speech-engine-cloud"]
    assert ok
    wizard.commit_config.assert_not_awaited()


def test_choosing_cloud_over_a_self_hosted_server_drops_that_servers_key() -> None:
    """A key issued for the self-hosted server is never sent to OpenAI: the
    Cloud choice blanks it (and an env-var name meant for that server) as it
    repoints the endpoint."""
    commit = engines.build_engine_commit(
        engines.ENGINE_CLOUD, facts=FACTS, transcription=SELF_HOSTED
    )
    # The table names no variable, so the service would read
    # REMOTE_WHISPER_API_KEY; the commit names none (Qodo review 2026-11-05).
    assert commit["transcription.remote_whisper"] == {
        "enabled": True,
        "api_endpoint": engines.OPENAI_TRANSCRIPTIONS_URL,
        "model": engines.OPENAI_WHISPER_MODEL,
        "api_key": "",
        "api_key_env_var": "",
    }
    by_env = {
        "default_provider": "faster-whisper",
        "remote_whisper": {
            "enabled": False,
            "api_endpoint": "http://localhost:8000/v1/audio/transcriptions",
            "api_key_env_var": "REMOTE_WHISPER_API_KEY",
        },
    }
    remote = engines.build_engine_commit(
        engines.ENGINE_CLOUD, facts=FACTS, transcription=by_env
    )["transcription.remote_whisper"]
    assert remote["api_key_env_var"] == ""
    assert "api_key" not in remote


# -- Qodo review (2026-11-05): Cloud sends the OpenAI provider's key only -------

#: Set while each case runs: the variables a retained table could name.
_FOREIGN_ENV = {
    "OTHER_SERVICE_TOKEN": "tok-other-env",
    "REMOTE_WHISPER_API_KEY": "tok-remote-default-env",
}


@pytest.mark.parametrize(
    "remote",
    [
        {"api_endpoint": engines.OPENAI_TRANSCRIPTIONS_URL, "api_key": "tok-other-service"},
        {"api_endpoint": engines.OPENAI_TRANSCRIPTIONS_URL, "api_key_env_var": "OTHER_SERVICE_TOKEN"},
        {"api_endpoint": engines.OPENAI_TRANSCRIPTIONS_URL},
        {"api_endpoint": "http://whisper.lan:9000/v1/audio/transcriptions", "api_key": "x"},
    ],
    ids=["key-at-openai", "named-var-at-openai", "default-var-at-openai", "default-var-self-hosted"],
)
def test_cloud_leaves_remote_whisper_no_credential_of_its_own(remote) -> None:
    """Qodo review (2026-11-05): a table already at OpenAI's endpoint kept its
    ``api_key`` / ``api_key_env_var``, and a table naming no variable kept the
    service's REMOTE_WHISPER_API_KEY default, so a disabled table's token for
    another service was revived and sent to OpenAI in place of the OpenAI
    provider's key. After the Cloud commit the table sends none of its own."""
    transcription = {
        "default_provider": "faster-whisper",
        "remote_whisper": {"enabled": False, **remote},
    }
    commit = engines.build_engine_commit(
        engines.ENGINE_CLOUD, facts=FACTS, transcription=transcription
    )
    written = {**transcription["remote_whisper"], **commit["transcription.remote_whisper"]}
    assert written["api_endpoint"] == engines.OPENAI_TRANSCRIPTIONS_URL
    assert written["enabled"] is True
    assert not engines.remote_whisper_own_key(written, _FOREIGN_ENV)


def test_cloud_over_a_saved_openai_whisper_with_its_own_key_uses_the_provider_key() -> None:
    """The "unchanged" shortcut held only on endpoint and model, so a saved
    table at OpenAI with a key of its own kept sending that key, while the
    Cloud row says it uses the OpenAI provider's key."""
    transcription = {
        "default_provider": "remote-whisper",
        "default_model": "whisper-1",
        "remote_whisper": {
            "enabled": True,
            "api_endpoint": engines.OPENAI_TRANSCRIPTIONS_URL,
            "api_key": "tok-retained",
            "api_key_env_var": "",
        },
    }
    commit = engines.build_engine_commit(
        engines.ENGINE_CLOUD, facts=FACTS, transcription=transcription
    )
    assert commit["transcription.remote_whisper"]["api_key"] == ""


def test_the_cloud_choice_never_sends_a_retained_key_to_openai(tmp_path, monkeypatch) -> None:
    """End to end over the real loader and the real remote-whisper request: a
    disabled table at OpenAI's endpoint holding another service's token (and
    naming that service's variable) is switched on by Cloud; the request to
    api.openai.com carries the OpenAI provider's key and neither retained one."""
    import sys

    from tldw_chatbook.Local_Ingestion import transcription_service as ts

    toml_text = _PROVIDER_KEY + (
        '[transcription]\ndefault_provider = "faster-whisper"\n'
        "[transcription.remote_whisper]\nenabled = false\n"
        f'api_endpoint = "{engines.OPENAI_TRANSCRIPTIONS_URL}"\n'
        'api_key = "tok-other-service"\napi_key_env_var = "OTHER_SERVICE_TOKEN"\n'
    )
    _real_config(tmp_path, monkeypatch, toml_text, _FOREIGN_ENV)
    fresh = sys.modules["tldw_chatbook.config"]
    saved = fresh.load_cli_config_and_ensure_existence()["transcription"]
    commit = engines.build_engine_commit(
        engines.ENGINE_CLOUD, facts=FACTS, transcription=saved
    )
    assert fresh.save_settings_to_cli_config(commit)
    fresh.load_cli_config_and_ensure_existence(force_reload=True)
    fresh.load_settings(force_reload=True)

    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    sent: list[tuple[str, dict]] = []

    class _Sent(Exception):
        pass

    def _post(url, **kwargs):
        sent.append((url, dict(kwargs.get("headers") or {})))
        raise _Sent()

    monkeypatch.setattr(ts.requests, "post", _post)
    with pytest.raises(Exception):
        ts._LegacyTranscriptionBackend._transcribe_with_remote_whisper(
            SimpleNamespace(), str(audio)
        )
    assert [url for url, _ in sent] == [engines.OPENAI_TRANSCRIPTIONS_URL]
    headers = sent[0][1]
    assert headers.get("Authorization") == "Bearer sk-provider-key"
    assert "tok-" not in str(headers)


# -- pre-merge review (2026-11-12): a gateway key is not an OpenAI key ---------

_GATEWAY_PROVIDER = (
    '[api_settings.openai]\napi_key = "sk-gateway-NOT-OPENAI"\n'
    'api_base_url = "https://llm-gateway.corp.example/v1"\n'
)


def test_the_cloud_choice_never_sends_a_gateway_key_to_openai(tmp_path, monkeypatch) -> None:
    """Pre-merge review (2026-11-12): ``[api_settings.openai]`` can point at
    another host (``api_base_url``, which chat_with_openai honours), and then
    its key belongs to that host. Setup offered Cloud on it, and the request to
    api.openai.com carried it. Neither the offer nor the send treats it as an
    OpenAI key now."""
    import os
    import sys

    from tldw_chatbook.Local_Ingestion import transcription_service as ts

    toml_text = _GATEWAY_PROVIDER + (
        '[transcription]\ndefault_provider = "faster-whisper"\n'
        "[transcription.remote_whisper]\nenabled = false\n"
        f'api_endpoint = "{engines.OPENAI_TRANSCRIPTIONS_URL}"\n'
    )
    settings = _real_config(tmp_path, monkeypatch, toml_text, {})
    assert engines.openai_key_configured(settings, os.environ) is False
    fresh = sys.modules["tldw_chatbook.config"]
    saved = fresh.load_cli_config_and_ensure_existence()["transcription"]
    # A Cloud choice saved earlier (or by hand) still must not spend it.
    commit = engines.build_engine_commit(
        engines.ENGINE_CLOUD, facts=FACTS, transcription=saved
    )
    assert fresh.save_settings_to_cli_config(commit)
    fresh.load_cli_config_and_ensure_existence(force_reload=True)
    fresh.load_settings(force_reload=True)

    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    sent: list[dict] = []

    class _Sent(Exception):
        pass

    def _post(url, **kwargs):
        sent.append(dict(kwargs.get("headers") or {}))
        raise _Sent()

    monkeypatch.setattr(ts.requests, "post", _post)
    with pytest.raises(ts.TranscriptionError):  # the service wraps _Sent
        ts._LegacyTranscriptionBackend._transcribe_with_remote_whisper(
            SimpleNamespace(), str(audio)
        )
    assert len(sent) == 1
    assert "sk-gateway" not in str(sent[0])
    assert "Authorization" not in sent[0]


@pytest.mark.parametrize(
    ("openai_table", "expected"),
    [
        ({}, True),
        ({"api_base_url": ""}, True),
        ({"api_base_url": "   "}, True),
        ({"api_base_url": "https://api.openai.com/v1"}, True),
        ({"api_base_url": "https://API.OpenAI.com/v1/"}, True),
        ({"api_base_url": "https://llm-gateway.corp.example/v1"}, False),
        ({"api_base": "https://llm-gateway.corp.example/v1"}, False),
        ({"base_url": "https://llm-gateway.corp.example/v1"}, False),
        ({"api_url": "https://llm-gateway.corp.example/v1"}, False),
        ({"endpoint": "https://llm-gateway.corp.example/v1"}, False),
        ({"api_base_url": "http://api.openai.com/v1"}, False),
        ({"api_base_url": "api.openai.com/v1"}, False),
        ({"api_base_url": "https://api.openai.com.evil.example/v1"}, False),
        ({"api_base_url": "https://evil.example/api.openai.com"}, False),
        # Every endpoint set must be OpenAI's, whichever one a caller reads.
        (
            {
                "api_base_url": "https://api.openai.com/v1",
                "base_url": "https://llm-gateway.corp.example/v1",
            },
            False,
        ),
    ],
)
def test_the_openai_provider_key_is_openais_only_for_openais_endpoint(
    openai_table, expected
) -> None:
    from tldw_chatbook.Chat.console_provider_endpoints import (
        openai_settings_send_to_openai,
    )

    assert openai_settings_send_to_openai(openai_table) is expected
    app_config = {"api_settings": {"openai": {"api_key": "sk-table-key", **openai_table}}}
    assert engines.openai_key_configured(app_config, {}) is expected
    env_only = {"api_settings": {"openai": dict(openai_table)}}
    assert engines.openai_key_configured(env_only, {"OPENAI_API_KEY": "sk-env"}) is expected


def test_saved_openai_whisper_on_a_gateway_key_is_no_tick_on_the_summary() -> None:
    gateway = {
        "openai": {
            "api_key": "sk-gateway-NOT-OPENAI",
            "api_base_url": "https://llm-gateway.corp.example/v1",
        }
    }
    row = _summary({"transcription": _SAVED_OPENAI, "api_settings": gateway}, {})[
        "Speech transcription"
    ]
    assert row.state == wizard_state.ROW_ATTENTION
    assert "no OpenAI key is available" in row.detail


def test_summary_names_openai_only_for_openais_endpoint() -> None:
    row = _speech_row({"transcription": SELF_HOSTED})
    assert row.state == wizard_state.ROW_CONFIGURED
    assert row.detail == "Whisper server at whisper.lan (for audio and video files)"


# -- review v5r1 R4: "Already available" keeps a model the user chose -----------


def test_already_available_keeps_a_model_the_user_chose_for_that_engine() -> None:
    facts = engines.EngineFacts(installed_engine="faster-whisper")
    assert (
        engines.build_engine_commit(
            engines.ENGINE_INSTALLED,
            facts=facts,
            transcription={"default_provider": "faster-whisper", "default_model": "large-v3"},
            dictation={"provider": "faster-whisper"},
        )
        == {}
    )


# -- TASK-45163: Console dictation follows the engine picked here ---------------


@pytest.mark.parametrize(
    ("target", "saved", "expected"),
    [
        # The shipped default yields to an installed Parakeet, so it is named.
        ("faster-whisper", "", "faster-whisper"),
        ("faster-whisper", "auto", "faster-whisper"),
        ("faster-whisper", "parakeet-onnx", "faster-whisper"),
        ("faster-whisper", "faster-whisper", None),
        # Any other default_provider wins by itself; only a leftover choice
        # in [dictation] would outrank it.
        ("parakeet-onnx", "", None),
        ("parakeet-onnx", "auto", None),
        ("parakeet-onnx", "parakeet-onnx", None),
        ("parakeet-onnx", "faster-whisper", "auto"),
        ("parakeet-mlx", "faster-whisper", "auto"),
        # A legacy id is read as the engine it means.
        ("parakeet-onnx", "lightning-whisper", "auto"),
        # Console ignores a cloud engine and one that is not installed, so
        # they outrank nothing and are the user's to keep.
        ("parakeet-onnx", "openai-whisper", None),
        ("parakeet-onnx", "canary", None),
        ("faster-whisper", "openai-whisper", "faster-whisper"),
    ],
)
def test_dictation_provider_commit(target, saved, expected) -> None:
    commit = engines.dictation_provider_commit(
        target, {"provider": saved}, ("faster-whisper", "lightning-whisper-mlx")
    )
    assert commit == ({} if expected is None else {"dictation": {"provider": expected}})
    assert wizard_state.commit_sections_allowed(commit)


@pytest.mark.parametrize("start", ["faster-whisper", "parakeet-onnx"])
def test_picking_faster_whisper_beats_an_installed_parakeet(monkeypatch, start) -> None:
    """The saved commit, read back by Console dictation's own resolver."""
    from tldw_chatbook.Chat import console_voice_input as cvi

    config = {"transcription": {"default_provider": start, "default_model": "base"}}
    monkeypatch.setattr(
        cvi, "installed_local_providers", lambda: ("parakeet-onnx", "faster-whisper")
    )
    monkeypatch.setattr(cvi, "_parakeet_source_ready", lambda model: True)
    monkeypatch.setattr(
        cvi,
        "get_cli_setting",
        lambda section, key, default=None: config.get(section, {}).get(key, default),
    )
    assert cvi.resolve().provider == "parakeet-onnx"

    commit = engines.build_engine_commit(
        engines.ENGINE_INSTALLED,
        facts=engines.EngineFacts(installed_engine="faster-whisper"),
        transcription=config["transcription"],
        dictation={},
    )
    for section, values in commit.items():
        config.setdefault(section, {}).update(values)

    assert cvi.resolve().provider == "faster-whisper"


def _outranked_step(
    monkeypatch,
    *,
    active=False,
    folder=False,
    loads=None,
    runtime=True,
    dictation="faster-whisper",
    **saved,
):
    """A re-run: Parakeet v2 is the default, but dictation names faster-whisper.

    ``loads`` is Console's own check for a model it can load: an answer, or a
    function of the model id; by default whether there is any source at all.
    """
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import PARAKEET_V2_MODEL
    from tldw_chatbook.Utils import local_stt_providers

    monkeypatch.setattr(
        local_stt_providers,
        "installed_local_providers",
        lambda: ("parakeet-onnx", "faster-whisper"),
    )
    if loads is None:
        loads = active or folder
    monkeypatch.setattr(
        engines,
        "parakeet_source_ready",
        lambda model, _precision: loads(model) if callable(loads) else loads,
    )
    monkeypatch.setattr(engines, "voice_detector_state", lambda: DependencyState.INTACT)
    wizard, step = _step(
        facts=engines.EngineFacts(installed_engine="faster-whisper", parakeet_mib=633),
        runtime=runtime,
        app_config={
            "transcription": {
                "default_provider": "parakeet-onnx",
                "default_model": PARAKEET_V2_MODEL,
                "default_language": "en",
                "default_precision": "int8",
                **saved,
            },
            "dictation": {"provider": dictation} if dictation else {},
        },
    )
    if active:
        installed = SimpleNamespace(
            descriptor=SimpleNamespace(reference=step._reference),
            active=True,
            ready=True,
            error=None,
        )
        step._service_factory = lambda: SimpleNamespace(
            list_installed=lambda: [installed]
        )
    return wizard, step


def _status(step) -> str:
    return str(step.query_one("#setup-speech-prefill", Static).render())


async def _loaded(pilot, step) -> None:
    await pilot.pause()
    step.on_show()
    for _ in range(100):
        await pilot.pause(0.02)
        if step._loaded and step.query("#setup-speech-prefill"):
            break
    await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["active", "folder"])
async def test_parakeet_is_offered_when_only_dictation_names_another_engine(
    monkeypatch, source
) -> None:
    wizard, step = _outranked_step(monkeypatch, **{source: True})
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        assert "Console dictation is set to faster-whisper" in _status(step)
        button = step.query_one("#setup-speech-use-as-default", Button)
        assert f'"{button.label}"' in _status(step)

        ok, error = await step.commit()
        assert (ok, error) == (True, "")
        wizard.commit_config.assert_not_awaited()  # an untouched re-run

        button.press()
        await pilot.pause(0.1)
        assert "will use Parakeet v2" in _status(step)
        assert not step.query("#setup-speech-use-as-default")
        assert (await step.commit())[0]
    assert wizard.commit_config.await_args.args[0]["dictation"] == {"provider": "auto"}


@pytest.mark.asyncio
async def test_picking_parakeet_again_moves_dictation_back_to_it(monkeypatch) -> None:
    wizard, step = _outranked_step(monkeypatch, active=True)
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        for choice in ("none", "parakeet"):
            step.query_one(f"#setup-speech-engine-{choice}", RadioButton).value = True
            await pilot.pause(0.1)
        assert "will use Parakeet v2" in _status(step)
        assert not any(b.display for b in step.query("#setup-speech-use-as-default"))
        assert (await step.commit())[0]
    assert wizard.commit_config.await_args.args[0]["dictation"] == {"provider": "auto"}


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [{}, {"active": True, "runtime": False}])
async def test_dictation_keeps_its_engine_when_parakeet_cannot_load(
    monkeypatch, state
) -> None:
    wizard, step = _outranked_step(monkeypatch, **state)
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        for choice in ("none", "parakeet"):
            step.query_one(f"#setup-speech-engine-{choice}", RadioButton).value = True
            await pilot.pause(0.1)
        assert not step.query("#setup-speech-use-as-default")
        assert _status(step).endswith("but Console dictation is set to faster-whisper.")
        assert (await step.commit())[0]
    wizard.commit_config.assert_not_awaited()


def _saving(wizard) -> dict:
    """Let the wizard's Next change the config the step reads; returns it."""
    config = wizard.app_instance.app_config

    async def commit(mutation) -> bool:
        for section, values in mutation.items():
            config.setdefault(section, {}).update(values)
        return True

    wizard.commit_config = AsyncMock(side_effect=commit)
    return config


async def _pick(pilot, step, choice: str) -> None:
    step.query_one(f"#setup-speech-engine-{choice}", RadioButton).value = True
    for _ in range(200):
        await pilot.pause(0.02)
        if step._engine == choice:
            return
    raise AssertionError(f"the step never took the pick {choice!r}")


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["active", "folder"])
async def test_going_back_to_parakeet_after_another_engine_was_saved(
    monkeypatch, source
) -> None:
    """It said "Already your default" from before Next, and saved nothing."""
    wizard, step = _outranked_step(monkeypatch, dictation="", **{source: True})
    config = _saving(wizard)
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        assert _status(step).startswith("Already your default: Parakeet v2")

        await _pick(pilot, step, "installed")
        assert (await step.commit())[0]
        assert config["transcription"]["default_provider"] == "faster-whisper"
        assert config["dictation"]["provider"] == "faster-whisper"

        step.on_show()  # Back
        await _pick(pilot, step, "parakeet")
        assert _status(step) == (
            "Parakeet v2 (English, INT8) will become your default when you "
            "continue (currently: faster-whisper)."
        )
        assert not any(b.display for b in step.query("#setup-speech-use-as-default"))
        assert (await step.commit())[0]
        assert config["transcription"]["default_provider"] == "parakeet-onnx"
        assert config["dictation"]["provider"] == "auto"

        step.on_show()  # Back once more: it is saved, and says so
        await pilot.pause(0.1)
        assert _status(step).startswith("Already your default: Parakeet v2")


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [{}, {"active": True, "runtime": False}])
async def test_picking_a_parakeet_that_cannot_load_promises_and_saves_nothing(
    monkeypatch, state
) -> None:
    wizard, step = _outranked_step(monkeypatch, dictation="", **state)
    config = _saving(wizard)
    config["transcription"].update(default_provider="faster-whisper", default_model="base")
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        for choice in ("none", "parakeet"):
            await _pick(pilot, step, choice)
        assert "will become your default" not in _status(step)
        assert (await step.commit())[0]
    wizard.commit_config.assert_not_awaited()


@pytest.mark.asyncio
async def test_next_right_after_picking_parakeet_saves_it(monkeypatch) -> None:
    """The step's own check for the model may still be running then."""
    wizard, step = _outranked_step(monkeypatch, dictation="", active=True)
    config = _saving(wizard)
    config["transcription"].update(default_provider="faster-whisper", default_model="base")
    monkeypatch.setattr(step, "_load_installed_state", lambda: None)
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        for choice in ("none", "parakeet"):
            await _pick(pilot, step, choice)
        assert step._loading
        assert (await step.commit())[0]
    assert config["transcription"]["default_provider"] == "parakeet-onnx"


@pytest.mark.asyncio
@pytest.mark.parametrize("ignored", ["openai-whisper", "canary"])
async def test_an_engine_console_ignores_is_not_named_or_erased(
    monkeypatch, ignored
) -> None:
    from tldw_chatbook.Chat import console_voice_input as cvi

    wizard, step = _outranked_step(monkeypatch, active=True, dictation=ignored)
    config = _saving(wizard)
    monkeypatch.setattr(
        cvi, "installed_local_providers", lambda: ("parakeet-onnx", "faster-whisper")
    )
    monkeypatch.setattr(cvi, "_parakeet_source_ready", lambda model: True)
    monkeypatch.setattr(
        cvi,
        "get_cli_setting",
        lambda section, key, default=None: config.get(section, {}).get(key, default),
    )
    assert cvi.resolve().provider == "parakeet-onnx"
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        assert _status(step).startswith("Already your default: Parakeet v2")
        assert not step.query("#setup-speech-use-as-default")
        for choice in ("none", "parakeet"):
            await _pick(pilot, step, choice)
        assert (await step.commit())[0]
    assert config["dictation"] == {"provider": ignored}


def test_parakeet_source_ready_never_raises(monkeypatch) -> None:
    from tldw_chatbook.STT import parakeet_sources

    asked = []
    monkeypatch.setattr(
        parakeet_sources,
        "parakeet_source_available",
        lambda key, **_kwargs: asked.append(key) or True,
    )
    key = parakeet_sources.ParakeetSourceKey.V3_INT8
    assert engines.parakeet_source_ready(key.model_id, key.precision)
    assert asked == [key]
    assert not engines.parakeet_source_ready("no-such-model", "int8")


@pytest.mark.parametrize("model", ["base", "distil-large-v3", ""])
def test_already_available_replaces_a_model_the_engine_cannot_load(model) -> None:
    """parakeet-mlx asked for a Whisper id (the shipped template's ``base``,
    or the older ``distil-large-v3``) 404s; that model is not a choice."""
    facts = engines.EngineFacts(installed_engine="parakeet-mlx")
    assert engines.build_engine_commit(
        engines.ENGINE_INSTALLED,
        facts=facts,
        transcription={"default_provider": "parakeet-mlx", "default_model": model},
    ) == {"transcription": {"default_model": "mlx-community/parakeet-tdt-0.6b-v2"}}


# -- review v5r1 R2: Cloud follows the provider's own credential rule ------------


@pytest.mark.parametrize(
    ("openai_table", "environ", "expected"),
    [
        ({"credential_source": "none", "api_key": "sk-table-key"}, {"OPENAI_API_KEY": "sk-env"}, False),
        ({"credential_source": "stored"}, {"OPENAI_API_KEY": "sk-env-key"}, False),
        ({"api_key_env_var": "MY_OPENAI"}, {"OPENAI_API_KEY": "sk-env-key"}, False),
        ({"api_key_env_var": "MY_OPENAI"}, {"MY_OPENAI": "sk-named-key"}, True),
        ({"credential_source": "environment", "api_key": "sk-table-key"}, {}, False),
        ({"api_key": "sk-table-key"}, {}, True),
    ],
)
def test_cloud_is_offered_only_on_a_key_the_provider_resolves(
    openai_table, environ, expected
) -> None:
    """Review R2 (TASK-34100.13): the F6 resolver ignored dev's ADR-012
    ``credential_source`` and a named ``api_key_env_var``, so Cloud was
    offered (and remote-whisper spent) a key the provider config excludes."""
    app_config = {"api_settings": {"openai": openai_table}}
    assert engines.openai_key_configured(app_config, environ) is expected


_REAL_TOML_CASES = [
    # Review F6: a legacy-only key is offered and sent alike.
    ('[API]\nopenai_api_key = "sk-legacy-only-key"\n', {}, "sk-legacy-only-key"),
    # The provider's own table outranks its environment variable.
    (_PROVIDER_KEY, {"OPENAI_API_KEY": "sk-env-key"}, "sk-provider-key"),
    ("", {"OPENAI_API_KEY": "sk-env-key"}, "sk-env-key"),
    (
        '[api_settings.openai]\napi_key = "<API_KEY_HERE>"\n'
        '[API]\nopenai_api_key = "sk-legacy-only-key"\n',
        {},
        "sk-legacy-only-key",
    ),
    ('[API]\nopenai_api_key = "<API_KEY_HERE>"\n', {}, ""),
    # Review R2: dev's ADR-012 credential_source and a named variable decide.
    (
        '[api_settings.openai]\ncredential_source = "none"\n'
        '[API]\nopenai_api_key = "sk-legacy-only-key"\n',
        {"OPENAI_API_KEY": "sk-env-key"},
        "",
    ),
    (
        '[api_settings.openai]\ncredential_source = "stored"\n',
        {"OPENAI_API_KEY": "sk-env-key"},
        "",
    ),
    (
        '[api_settings.openai]\napi_key_env_var = "MY_OPENAI"\n',
        {"OPENAI_API_KEY": "sk-env-key", "MY_OPENAI": "sk-named-key"},
        "sk-named-key",
    ),
    # Pre-merge review (2026-11-12): the provider points at another host, so
    # neither its key nor the environment's is an OpenAI key.
    (
        '[api_settings.openai]\napi_key = "sk-gateway-NOT-OPENAI"\n'
        'api_base_url = "https://llm-gateway.corp.example/v1"\n',
        {"OPENAI_API_KEY": "sk-env-key"},
        "",
    ),
    (
        '[api_settings.openai]\napi_base_url = "https://api.openai.com/v1"\n'
        'api_key = "sk-provider-key"\n',
        {},
        "sk-provider-key",
    ),
]


@pytest.mark.parametrize(("toml_text", "environ", "expected"), _REAL_TOML_CASES)
def test_readiness_and_spend_read_one_real_config_alike(
    tmp_path, monkeypatch, toml_text, environ, expected
) -> None:
    """T-G13-6: both halves read the same real TOML through the real loader
    (no stand-in for get_cli_setting): the Speech step's Cloud offer and the
    key remote-whisper sends to api.openai.com agree."""
    import os

    from tldw_chatbook.Local_Ingestion import transcription_service as ts

    settings = _real_config(tmp_path, monkeypatch, toml_text, environ)
    offered = engines.openai_key_configured(settings, os.environ)
    sent = ts._openai_key_for_endpoint(engines.OPENAI_TRANSCRIPTIONS_URL)
    assert sent == expected
    assert offered is bool(expected)


# -- review v5r2 LV1-F1: OpenAI Whisper saved, but no key to send -------------

_SAVED_OPENAI = {
    "default_provider": "remote-whisper",
    "default_model": "whisper-1",
    "remote_whisper": {
        "enabled": True,
        "api_endpoint": engines.OPENAI_TRANSCRIPTIONS_URL,
        "api_key_env_var": "",
    },
}
#: The live case: credential_source = "stored" with nothing stored, and the
#: key only in the environment -- the provider rule excludes it.
_STORED_NOTHING = {"openai": {"credential_source": "stored"}}
_ENV_ONLY = {"OPENAI_API_KEY": "sk-env-only-key"}


def test_saved_openai_whisper_without_a_key_says_so_on_the_step() -> None:
    """Review LV1-F1 (TASK-34100.13): the step hid Cloud and said "Nothing is
    changed. Set dictation up later…" -- as if no dictation were saved --
    while [transcription] still sent audio files to OpenAI with no key."""
    app_config = {"transcription": _SAVED_OPENAI, "api_settings": _STORED_NOTHING}
    facts = engines.detect_engine_facts(app_config, environ=_ENV_ONLY)
    assert facts.openai_key is False
    assert facts.kept_openai == engines.KEPT_OPENAI_NO_KEY
    assert engines.saved_engine(_SAVED_OPENAI, facts) == engines.ENGINE_NONE
    none = engines.engine_choices(facts)[0]
    assert none.key == engines.ENGINE_NONE
    assert none.detail.startswith("Nothing is changed: ")
    assert "OpenAI Whisper" in none.detail
    assert "no OpenAI key is available" in none.detail
    assert "Settings ▸ Providers & Models" in none.detail
    assert "Set dictation up later" not in none.detail


def test_saved_openai_whisper_without_a_key_is_no_tick_on_the_summary() -> None:
    rows = {
        row.label: row
        for row in wizard_state.build_summary_rows(
            {"transcription": _SAVED_OPENAI, "api_settings": _STORED_NOTHING},
            _ENV_ONLY,
            rag_deps_installed=True,
        )
    }
    row = rows["Speech transcription"]
    assert row.state == wizard_state.ROW_ATTENTION
    assert "OpenAI Whisper" in row.detail
    assert "no OpenAI key is available" in row.detail
    assert "Settings ▸ Providers & Models" in row.detail


@pytest.mark.parametrize(
    ("remote_extra", "environ", "app_extra"),
    [
        # A key given to the endpoint itself, or through the variable it names.
        ({"api_key": "sk-their-own"}, {}, {}),
        ({"api_key_env_var": "REMOTE_WHISPER_API_KEY"}, {"REMOTE_WHISPER_API_KEY": "sk-rw"}, {}),
        # A legacy [API] key, which the Summary's raw config read has not folded.
        ({}, {}, {"API": {"openai_api_key": "sk-legacy-only-key"}}),
    ],
)
def test_saved_openai_whisper_with_a_key_it_can_send_keeps_its_tick(
    remote_extra, environ, app_extra
) -> None:
    """The controls: any key the transcription service would send (its own
    key, its named variable, or the OpenAI provider's, a legacy one included)
    keeps the ✓ -- the attention mark is only for a key nothing resolves."""
    transcription = {
        **_SAVED_OPENAI,
        "remote_whisper": {**_SAVED_OPENAI["remote_whisper"], **remote_extra},
    }
    rows = {
        row.label: row
        for row in wizard_state.build_summary_rows(
            {"transcription": transcription, **app_extra},
            environ,
            rag_deps_installed=True,
        )
    }
    row = rows["Speech transcription"]
    assert row.state == wizard_state.ROW_CONFIGURED
    assert row.detail == "OpenAI Whisper (cloud; for audio and video files)"


def test_saved_openai_whisper_with_its_own_key_says_it_is_kept() -> None:
    transcription = {
        **_SAVED_OPENAI,
        "remote_whisper": {**_SAVED_OPENAI["remote_whisper"], "api_key": "sk-their-own"},
    }
    facts = engines.detect_engine_facts(
        {"transcription": transcription, "api_settings": _STORED_NOTHING},
        environ=_ENV_ONLY,
    )
    assert facts.kept_openai == engines.KEPT_OPENAI_KEYED
    detail = engines.engine_choices(facts)[0].detail
    assert detail.startswith("Nothing is changed: ")
    assert "keep going to OpenAI Whisper" in detail
    assert "no OpenAI key" not in detail


@pytest.mark.asyncio
async def test_an_untouched_step_over_keyless_openai_whisper_shows_it_and_writes_nothing() -> None:
    from dataclasses import replace

    facts = replace(FACTS, openai_key=False, kept_openai=engines.KEPT_OPENAI_NO_KEY)
    wizard, step = _step(facts=facts, app_config={"transcription": _SAVED_OPENAI})
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        pressed = [
            b.id for b in step.query("#setup-speech-engine RadioButton") if b.value
        ]
        detail = str(step.query_one("#setup-speech-engine-detail", Static).render())
        ok, _ = await step.commit()
    assert pressed == ["setup-speech-engine-none"]
    assert "no OpenAI key is available" in detail
    assert ok
    wizard.commit_config.assert_not_awaited()


def _summary(config, environ) -> dict:
    return {
        row.label: row
        for row in wizard_state.build_summary_rows(
            config, environ, rag_deps_installed=True
        )
    }


def _pressed(step) -> list[str]:
    return [b.id for b in step.query("#setup-speech-engine RadioButton") if b.value]


async def _until_pressed(pilot, step, button_id: str) -> None:
    for _ in range(40):
        await pilot.pause(0.05)
        if _pressed(step) == [button_id]:
            return


_LV1_F1_TOML = """\
[api_settings.openai]
credential_source = "stored"

[transcription]
default_provider = "remote-whisper"
default_model = "whisper-1"

[transcription.remote_whisper]
enabled = true
api_endpoint = "https://api.openai.com/v1/audio/transcriptions"
api_key_env_var = ""
"""


class _LiveWizard:
    """The app's own wizard reads the config file as it is now (review F8)."""

    reads_live_config = True

    def __init__(self, app_config) -> None:
        self.app_instance = SimpleNamespace(app_config=app_config)
        self.commit_config = AsyncMock(return_value=True)
        self.rerun = True


@pytest.mark.asyncio
async def test_a_real_keyless_openai_whisper_config_reads_as_kept_on_the_step(
    tmp_path, monkeypatch
) -> None:
    """Review TEF-3 (TASK-34100.13): the only mounted LV1-F1 test injected its
    facts, and injected facts skip detection. This one builds the step the way
    the wizard does -- no facts -- over the live LV1-F1 state read by the real
    loader: ``credential_source = "stored"`` with nothing stored, the key only
    in OPENAI_API_KEY, and remote-whisper saved at OpenAI's endpoint.

    Both detections are on the path: the constructor's, and the one ``on_show``
    runs (``refresh_engine_facts``). The test waits for the show's detection
    to have run, then rebuilds the step from what it left, so a blind
    on-show detection cannot hide behind a correct constructor one."""
    monkeypatch.delenv("REMOTE_WHISPER_API_KEY", raising=False)
    settings = _real_config(tmp_path, monkeypatch, _LV1_F1_TOML, _ENV_ONLY)
    shown = []
    real_refresh = engines.refresh_engine_facts

    def spy(target) -> None:
        real_refresh(target)
        shown.append(target._engine_facts)

    monkeypatch.setattr(engines, "refresh_engine_facts", spy)
    wizard = _LiveWizard(settings)
    step = SpeechSetupStep(
        wizard=wizard,
        config=WizardStepConfig(id="speech", title="Speech", step_number=6),
        service_factory=_FakeService,
        runtime_installed=lambda: True,
    )
    assert step._facts_injected is False
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        # A step mounted on its own stays visibility-hidden (the wizard's
        # .wizard-step rule), so no Show arrives: show it as the wizard does.
        step.on_show()
        assert shown, "on_show did not run the engine re-detection"
        await step.recompose()
        await _until_pressed(pilot, step, "setup-speech-engine-none")
        pressed = _pressed(step)
        labels = _labels(step)
        detail = str(step.query_one("#setup-speech-engine-detail", Static).render())
        ok, _ = await step.commit()
    assert pressed == ["setup-speech-engine-none"]
    assert not any(label.startswith("Cloud") for label in labels)
    assert detail == engines.KEPT_OPENAI_NO_KEY_DETAIL
    assert ok
    wizard.commit_config.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_key_saved_later_in_the_run_preselects_the_saved_cloud_choice(
    monkeypatch,
) -> None:
    """Review G13-R2-02 (TASK-34100.13): the step derived its engine once, at
    wizard construction. A key saved on Provider later in the run re-detected
    ``openai_key=True`` on show, but the engine stayed "No dictation for now"
    ("Nothing is changed. Set dictation up later…") with Cloud unpressed,
    while the Summary ticked "OpenAI Whisper" over the same config. An
    untouched step now re-derives the saved choice when it is shown."""
    import os

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("REMOTE_WHISPER_API_KEY", raising=False)
    app_config = {"transcription": _SAVED_OPENAI, "api_settings": {"openai": {}}}
    wizard = SimpleNamespace(
        app_instance=MagicMock(app_config=app_config),
        commit_config=AsyncMock(return_value=True),
        rerun=True,
    )
    step = SpeechSetupStep(
        wizard=wizard,
        config=WizardStepConfig(id="speech", title="Speech", step_number=6),
        service_factory=_FakeService,
        runtime_installed=lambda: True,
    )
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await _until_pressed(pilot, step, "setup-speech-engine-none")
        assert _pressed(step) == ["setup-speech-engine-none"]
        # Provider saves the key and mirrors it into app_config.
        app_config["api_settings"] = {"openai": {"api_key": "sk-saved-on-provider"}}
        step.on_show()
        await _until_pressed(pilot, step, "setup-speech-engine-cloud")
        pressed = _pressed(step)
        detail = str(step.query_one("#setup-speech-engine-detail", Static).render())
        ok, _ = await step.commit()
    summary = _summary(app_config, dict(os.environ))["Speech transcription"]
    assert summary.state == wizard_state.ROW_CONFIGURED
    assert summary.detail == "OpenAI Whisper (cloud; for audio and video files)"
    assert pressed == ["setup-speech-engine-cloud"]  # the step agrees
    assert detail == engines.CLOUD_DETAIL
    assert ok
    wizard.commit_config.assert_not_awaited()  # still nothing chosen this run


def test_re_detection_never_overrides_a_choice_made_this_run() -> None:
    """The control: only an untouched step follows the saved config."""
    wizard, step = _step(engine=engines.ENGINE_PARAKEET, app_config={})
    step._facts_injected = False
    step.wizard.app_instance.app_config = {
        "transcription": _SAVED_OPENAI,
        "api_settings": {"openai": {"api_key": "sk-saved-on-provider"}},
    }
    step.refresh = lambda **_: None
    engines.refresh_engine_facts(step)
    assert step._engine == engines.ENGINE_PARAKEET


@pytest.mark.parametrize(
    ("openai_table", "environ", "agree_on"),
    [
        # Review RR1-01: the live LV1-F1 state. The template names
        # api_key_env_var; credential_source = "stored" excludes it.
        (
            {"credential_source": "stored", "api_key_env_var": "OPENAI_API_KEY"},
            _ENV_ONLY,
            False,
        ),
        ({"credential_source": "none", "api_key": "sk-table-key"}, {}, False),
        (
            {"credential_source": "environment", "api_key": "sk-table-key"},
            {},
            False,
        ),
        # Controls: a key the provider resolves ticks both rows.
        ({"api_key_env_var": "OPENAI_API_KEY"}, _ENV_ONLY, True),
        ({"credential_source": "stored", "api_key": "sk-table-key"}, {}, True),
        (
            {"credential_source": "environment", "api_key_env_var": "OPENAI_API_KEY"},
            _ENV_ONLY,
            True,
        ),
    ],
)
def test_the_summary_provider_and_speech_rows_read_one_key_state(
    openai_table, environ, agree_on
) -> None:
    """Review RR1-01 (TASK-34100.13): in the LV1-F1 state the Summary showed
    "✓ Provider — OpenAI" (and Start chatting) directly above "✗ Speech
    transcription — … no OpenAI key is available". Readiness, the Provider
    step and Console all said no key: the Provider row counted an environment
    key the provider's ``credential_source`` excludes."""
    config = {
        "transcription": _SAVED_OPENAI,
        "api_settings": {"openai": openai_table},
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
    }
    rows = _summary(config, environ)
    provider_ticked = rows["Provider"].state == wizard_state.ROW_CONFIGURED
    speech_ticked = rows["Speech transcription"].state == wizard_state.ROW_CONFIGURED
    assert (provider_ticked, speech_ticked) == (agree_on, agree_on)


# -- review v5r2 LV1-F2: the Language Select survives a recompose mid-mount ------


@pytest.mark.asyncio
async def test_the_language_select_survives_being_pruned_mid_mount() -> None:
    """Review LV1-F2 (TASK-34100.13): under load a mounted walk and a Speech
    test raised NoMatches('#label' on SelectCurrent) from Select._on_mount.
    The step recomposes from a dozen places (show, reload, every install
    state), and a recompose or teardown that prunes the Language Select
    inside its own mount cascade hits Textual's unguarded #label lookup
    (TASK-1960). Dev's Speech step had no Select; this branch added it, so it
    uses the project's PruneSafeSelect. The state is reconstructed as in
    Tests/Widgets/test_prune_safe_select.py (a stock Select raises in it)."""
    from textual import events
    from textual.widgets._select import SelectCurrent

    _wizard, step = _step()
    async with _Host(step).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await _parakeet_step(pilot, step)
        select = step.query_one("#setup-speech-language", Select)
        current = select.query_one(SelectCurrent)
        await current.query_children("*").remove()
        select.set_reactive(Select.value, Select.NULL)
        select._pruning = True
        current._pruning = True
        select._on_mount(events.Mount())


# -- fourth review of TASK-45163 -------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("opted_in", ["picked", "acted"])
async def test_an_active_model_console_cannot_load_is_not_promised_or_saved(
    monkeypatch, opted_in
) -> None:
    """Active, but its preferred folder is gone or the voice detection is."""
    wizard, step = _outranked_step(
        monkeypatch,
        dictation="",
        active=True,
        loads=False,
        default_provider="faster-whisper",
        default_model="base",
    )
    _saving(wizard)
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        for choice in ("none", "parakeet"):
            await _pick(pilot, step, choice)
        if opted_in == "acted":  # its activation could not save the preference
            step._acted_this_run, step._engine_chosen = True, False
            step.refresh(recompose=True)
            await pilot.pause(0.1)
        assert "will become your default" not in _status(step)
        assert "cannot be loaded now" in str(
            step.query_one("#setup-speech-status", Static).render()
        )
        activate = [b for b in step.query(Button) if str(b.label) == "Activate"]
        assert [b.disabled for b in activate] == [False], "the way out"
        assert (await step.commit())[0]
    wizard.commit_config.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["fr", "fr_FR.UTF-8"])
@pytest.mark.parametrize("v3", [True, False])
async def test_picking_parakeet_keeps_the_saved_language(
    monkeypatch, language, v3
) -> None:
    """It opened on English, so French became the English-only model."""
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import PARAKEET_V3_MODEL

    wizard, step = _outranked_step(
        monkeypatch,
        dictation="",
        loads=lambda model: v3 or model != PARAKEET_V3_MODEL,
        default_provider="faster-whisper",
        default_model="small",
        default_language=language,
    )
    config = _saving(wizard)
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        await _pick(pilot, step, "parakeet")
        assert (await step.commit())[0]
    if v3:
        assert config["transcription"]["default_model"] == PARAKEET_V3_MODEL
        assert config["transcription"]["default_language"] == "fr"
    else:
        wizard.commit_config.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_locale_spelling_is_the_same_saved_default(monkeypatch) -> None:
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import PARAKEET_V3_MODEL

    _wizard, step = _outranked_step(
        monkeypatch,
        dictation="",
        loads=True,
        default_model=PARAKEET_V3_MODEL,
        default_language="de_DE",
        default_precision="f32",
    )
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        assert _status(step) == "Already your default: Parakeet v3 (German, F32)."


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["next", "button", "language"])
@pytest.mark.parametrize("saved", ["auto", "zh"])
async def test_a_language_the_step_has_no_row_for_is_replaced_only_on_purpose(
    monkeypatch, saved, how
) -> None:
    wizard, step = _outranked_step(
        monkeypatch,
        dictation="",
        loads=True,
        default_provider="faster-whisper",
        default_model="small",
        default_language=saved,
    )
    config = _saving(wizard)
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        await _pick(pilot, step, "parakeet")
        assert "Use Parakeet v2 (English, INT8) as my default" in _status(step)
        button = step.query_one("#setup-speech-use-as-default", Button)
        assert button.display
        if how == "button":
            button.press()
        elif how == "language":
            step.query_one("#setup-speech-language", Select).value = "de"
        for _ in range(200):
            await pilot.pause(0.02)
            if how == "next" or (step._acted() and not step._loading):
                break
        assert (await step.commit())[0]
    language = config["transcription"]["default_language"]
    assert language == {"next": saved, "button": "en", "language": "de"}[how]


@pytest.mark.asyncio
async def test_a_folder_saved_here_counts_after_back(monkeypatch) -> None:
    """The line still answered for the time before the folder was saved."""
    from tldw_chatbook.STT.parakeet_sources import ParakeetSourceKey

    folder: list[bool] = []
    wizard, step = _outranked_step(
        monkeypatch,
        dictation="",
        loads=lambda _model: bool(folder),
        default_provider="faster-whisper",
        default_model="base",
    )
    _saving(wizard)
    save = wizard.commit_config.side_effect

    async def commit(mutation, *, after_write=None) -> bool:
        if after_write is not None:
            folder.append(True)
        return await save(mutation)

    wizard.commit_config = AsyncMock(side_effect=commit)
    source_service = wizard.app_instance._ensure_parakeet_source_service.return_value
    source_service.prepare_config_commit.return_value = SimpleNamespace(
        section_values={"transcription": {"parakeet_external_sources": {}}}
    )
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        await _pick(pilot, step, "parakeet")
        step._pending_external_selection = SimpleNamespace(
            key=ParakeetSourceKey.V2_INT8
        )
        assert (await step.commit())[0]

        await _loaded(pilot, step)  # Back
        await _pick(pilot, step, "installed")
        assert (await step.commit())[0]
        await _loaded(pilot, step)  # Back
        await _pick(pilot, step, "parakeet")
        assert "will become your default" in _status(step)


@pytest.mark.parametrize("store", [True, False])
def test_the_source_check_creates_no_model_store(monkeypatch, tmp_path, store) -> None:
    """Asking the managed store makes its folders (review Minor 12)."""
    from tldw_chatbook.Model_Artifacts import store as store_module
    from tldw_chatbook.STT import parakeet_sources

    root = tmp_path / "models"
    if store:
        root.mkdir()
    monkeypatch.setattr(store_module, "managed_model_artifact_root", lambda: root)
    asked: list[dict] = []
    monkeypatch.setattr(
        parakeet_sources,
        "parakeet_source_available",
        lambda _key, **kwargs: asked.append(kwargs) or True,
    )
    key = parakeet_sources.ParakeetSourceKey.V2_INT8
    assert engines.parakeet_source_ready(key.model_id, key.precision)
    if store:
        assert asked == [{}]
    else:
        assert asked[0]["active_managed"](key.model_id, key.precision) is None
        assert asked[0]["vad_ready"]() is False
    assert root.exists() is store


# -- fifth review of TASK-45163 --------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("ready", [True, False])
@pytest.mark.parametrize(
    "state",
    [DependencyState.INTACT, DependencyState.DAMAGED, DependencyState.UNKNOWN],
)
async def test_a_damaged_voice_detector_is_repaired_by_installing_again(
    monkeypatch, state, ready
) -> None:
    """It said to activate again, or to delete the model: neither replaced it."""
    _wizard, step = _outranked_step(
        monkeypatch, dictation="", active=True, loads=False
    )
    detector = state is DependencyState.INTACT
    monkeypatch.setattr(engines, "voice_detector_state", lambda: state)
    [item] = step._service_factory().list_installed()
    item.ready = item.active = ready
    pressed: list[bool] = []
    monkeypatch.setattr(step, "_preflight_install", lambda: pressed.append(True))
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        await _pick(pilot, step, "none")
        await _pick(pilot, step, "parakeet")
        status = str(step.query_one("#setup-speech-status", Static).render())
        install = step.query("#setup-speech-install")
        assert ("voice detection files" in status) is not detector
        assert bool(install) is not detector
        if not detector:
            assert "delete it" not in status
            install.first(Button).press()
            await pilot.pause(0.1)
    assert bool(pressed) is not detector


@pytest.mark.asyncio
async def test_a_model_that_loads_never_has_its_detector_checked(monkeypatch) -> None:
    _wizard, step = _outranked_step(monkeypatch, dictation="", active=True)
    asked: list[bool] = []
    monkeypatch.setattr(
        engines,
        "voice_detector_state",
        lambda: asked.append(True) or DependencyState.INTACT,
    )
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        assert "Installed and active." in str(
            step.query_one("#setup-speech-status", Static).render()
        )
    assert asked == []


# -- sixth review of TASK-45163 --------------------------------------------------


@pytest.mark.asyncio
async def test_an_intact_model_that_is_not_ready_can_be_activated(monkeypatch) -> None:
    """Repairing the shared detector elsewhere left it here with Delete only."""
    _wizard, step = _outranked_step(monkeypatch, dictation="", active=True, loads=False)
    [item] = step._service_factory().list_installed()
    item.ready = item.active = False
    pressed: list[bool] = []
    monkeypatch.setattr(step, "_activate_model", lambda: pressed.append(True))
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        await _pick(pilot, step, "parakeet")
        status = str(step.query_one("#setup-speech-status", Static).render())
        assert "activate it" in status.lower()
        assert not step.query_one(".model-delete", Button).disabled
        activate = step.query_one(".model-activate", Button)
        assert not activate.disabled
        activate.press()
        await pilot.pause(0.1)
    assert pressed == [True]


@pytest.mark.asyncio
async def test_a_detector_repair_names_its_own_size_and_leaves_delete(
    monkeypatch,
) -> None:
    """The card still announced the whole model: 633 MiB for 2."""
    _wizard, step = _outranked_step(monkeypatch, dictation="", active=True, loads=False)
    monkeypatch.setattr(
        engines, "voice_detector_state", lambda: DependencyState.DAMAGED
    )
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        await _pick(pilot, step, "parakeet")
        card = str(step.query_one("#setup-speech-recommendation", Static).render())
        assert "One-time 2 MiB download" in card
        assert not step.query_one(".model-delete", Button).disabled
        assert not step.query(".model-activate")
        assert not step.query_one("#setup-speech-install", Button).disabled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_installed", "interrupted"), [(True, False), (True, True), (False, False)]
)
async def test_a_detector_repair_keeps_the_users_own_folder(
    monkeypatch, tmp_path, model_installed, interrupted
) -> None:
    """Installing the model picks the managed copy; repairing its detector does not.

    Finishing an install that stopped before the detector is installing."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import (
        forget_unfinished,
        remember_unfinished,
    )
    from tldw_chatbook.Model_Artifacts.service import ModelArtifactService
    from tldw_chatbook.UI.Wizards import first_run_speech_step as module

    wizard, step = _outranked_step(monkeypatch, dictation="", folder=True)
    preferred: list[object] = []
    wizard.app_instance._ensure_parakeet_source_service = lambda: SimpleNamespace(
        prefer_managed=preferred.append
    )
    item = SimpleNamespace(
        descriptor=SimpleNamespace(reference=step._reference),
        active=False,
        ready=False,  # a check of the store takes it; that is no answer
        error=None,
    )
    store = ModelArtifactService(tmp_path / "store")
    store.list_installed = lambda: [item] if model_installed else []
    if interrupted:
        remember_unfinished(store, step._reference)
    step._service_factory = lambda: store

    async def provision(*_args, **_kwargs) -> None:
        # What the install leaves behind is no answer.
        forget_unfinished(store, step._reference.artifact_id)

    monkeypatch.setattr(module, "run_parakeet_provision", provision)
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        step._pending_report = SimpleNamespace(
            root=step._reference,
            entries=[
                SimpleNamespace(ref=step._reference, already_installed=model_installed)
            ],
        )
        step._provision_install()
        for _ in range(100):
            await pilot.pause(0.02)
            if step._acted_this_run:
                break
        assert step._acted_this_run
    assert bool(preferred) is not (model_installed and not interrupted)


# -- seventh review of TASK-45163 ------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("ready", [True, False])
async def test_an_unreadable_detector_offers_another_look_and_no_repair(
    monkeypatch, ready
) -> None:
    """A repair of files nobody could read downloaded nothing and said it worked."""
    _wizard, step = _outranked_step(monkeypatch, dictation="", active=True, loads=False)
    states = [DependencyState.UNREADABLE]
    monkeypatch.setattr(engines, "voice_detector_state", lambda: states[-1])
    [item] = step._service_factory().list_installed()
    item.ready = item.active = ready
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        await _pick(pilot, step, "parakeet")
        status = str(step.query_one("#setup-speech-status", Static).render())
        assert "could not be read" in status
        assert "damaged" not in status
        assert not step.query("#setup-speech-install")
        assert not step.query(".model-activate")
        assert not step.query_one(".model-delete", Button).disabled

        states.append(DependencyState.INTACT)
        monkeypatch.setattr(engines, "parakeet_source_ready", lambda *_source: ready)
        step.query_one("#setup-speech-retry", Button).press()
        for _ in range(100):
            await pilot.pause(0.02)
            shown = step.query("#setup-speech-status")
            status = str(shown.first(Static).render()) if shown else ""
            if step._loaded and status and "could not be read" not in status:
                break
        assert "activate it" in status.lower() or "Installed and active." in status


@pytest.mark.asyncio
async def test_an_unreadable_detector_does_not_hide_the_models_own_error(
    monkeypatch,
) -> None:
    """It said the model was fine, and Check again led nowhere."""
    _wizard, step = _outranked_step(monkeypatch, dictation="", active=True, loads=False)
    monkeypatch.setattr(
        engines, "voice_detector_state", lambda: DependencyState.UNREADABLE
    )
    [item] = step._service_factory().list_installed()
    item.ready = item.active = False
    item.error = "readiness: invalid record"
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await _loaded(pilot, step)
        await _pick(pilot, step, "parakeet")
        status = str(step.query_one("#setup-speech-status", Static).render())
        assert "not ready to use" in status
        assert not step.query_one(".model-activate", Button).disabled
        assert not step.query_one(".model-delete", Button).disabled
