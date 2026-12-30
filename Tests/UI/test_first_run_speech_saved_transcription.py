"""TASK-34100.10 AC#11 (new-voice-speech-01): a re-run reads the saved speech settings.

After a restart, ``app.app_config`` is ``load_settings()``'s projection, which
carries no ``[transcription]`` table (a known drop,
Tests/test_config_load_settings_table_guard.py). The Speech step read
``app_config['transcription']``, so a re-run over a saved German Parakeet v3
showed the template: English v2 preselected, no "Already your default" line,
"No existing local transcribe.cpp GGUF configured." beside a configured GGUF,
and nothing warned before an install replaced the saved default. The old
tests passed ``app_config={'transcription': {...}}`` by hand; these build the
step from a real ``load_settings()`` over a seeded config.toml.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from textual.app import ComposeResult
from textual.widgets import Static

from Tests.Backup_Recovery.config_test_support import install_config_source
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.UI.Wizards import first_run_speech_engine as engines
from tldw_chatbook.UI.Wizards.BaseWizard import WizardStepConfig
from tldw_chatbook.UI.Wizards.first_run_speech_step import SpeechSetupStep

_BUNDLE = str(
    Path(__file__).resolve().parents[2] / "tldw_chatbook/css/tldw_cli_modular.tcss"
)

_SAVED = """
[transcription]
default_provider = "parakeet-onnx"
default_model = "nemo-parakeet-tdt-0.6b-v3"
default_language = "de"
default_precision = "f32"

[transcription.transcribe_cpp]
model_path = "{gguf}"
"""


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


class _LiveWizard(SimpleNamespace):
    """The app's own wizard reads the config file as it is now."""

    reads_live_config = True


@pytest.fixture
def restarted_settings(monkeypatch, tmp_path) -> dict:
    """``load_settings()`` over a config.toml that saved German v3 and a GGUF."""
    gguf = tmp_path / "whisper-de.gguf"
    gguf.write_bytes(b"GGUF")
    config_path = tmp_path / "config.toml"
    config_path.write_text(_SAVED.format(gguf=gguf), encoding="utf-8")
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    fresh = install_config_source(monkeypatch)
    return fresh.load_settings(force_reload=True)


def _step(wizard, *, runtime: bool = True) -> SpeechSetupStep:
    step = SpeechSetupStep(
        wizard=wizard,
        config=WizardStepConfig(id="speech", title="Speech", step_number=6),
        service_factory=_FakeService,
        runtime_installed=lambda: runtime,
        engine=engines.ENGINE_PARAKEET,
        engine_facts=engines.EngineFacts(parakeet_mib=633),
    )
    step._engine_chosen = False  # where a re-run starts, not a pick made in it
    return step


def _wizard(cls, app_config, *, rerun: bool = True) -> object:
    return cls(
        app_instance=MagicMock(app_config=app_config),
        commit_config=AsyncMock(return_value=True),
        rerun=rerun,
    )


@pytest.mark.parametrize("wizard_cls", [SimpleNamespace, _LiveWizard])
def test_a_restarted_rerun_preselects_the_saved_language_and_precision(
    restarted_settings, wizard_cls
) -> None:
    step = _step(_wizard(wizard_cls, restarted_settings))

    assert (step._selected_language, step._selected_precision) == ("de", "f32")
    assert step._prefill_status_text() == (
        "Already your default: Parakeet v3 (German, F32)."
    )
    assert step._transcribe_cpp_configured is True


def test_choosing_another_model_warns_before_an_install_replaces_the_default(
    restarted_settings,
) -> None:
    step = _step(_wizard(SimpleNamespace, restarted_settings))
    step._selected_language, step._selected_precision = "en", "int8"

    status = step._prefill_status_text()

    assert status.startswith(
        "Your default is Parakeet v3 (German, F32)"
    ), status
    assert "will replace it" in status
    assert step._model_label() in status


def test_a_precision_only_change_warns_and_names_both_precisions(
    restarted_settings,
) -> None:
    """Review r1 (TEV-g02-06, F4): saved German F32, picked German INT8.

    The precision clause of the "differs" check had no test, and the warning
    named the default without its precision, so the change was invisible.
    """
    step = _step(_wizard(SimpleNamespace, restarted_settings))
    step._selected_language, step._selected_precision = "de", "int8"

    status = step._prefill_status_text()

    assert status == (
        "Your default is Parakeet v3 (German, F32) — installing or "
        "activating Parakeet v3 (German, INT8) here will replace it."
    ), status


def test_without_the_runtime_a_changed_pick_promises_no_install(
    restarted_settings,
) -> None:
    """Review r1 (g02-r1-07): no onnx-asr runtime means Install is disabled.

    The non-Parakeet branch already states the fact without pointing at a
    control that isn't there (NEW-2); the Parakeet-default warning now does too.
    """
    step = _step(_wizard(SimpleNamespace, restarted_settings), runtime=False)
    step._selected_language, step._selected_precision = "en", "int8"

    assert step._prefill_status_text() == (
        "Your default is Parakeet v3 (German, F32)."
    )


def test_a_first_run_names_the_dictation_engine_the_template_picked(
    monkeypatch, tmp_path
) -> None:
    """Review r1 (g02-r1-02), kept on purpose: a fresh config.toml already
    names a dictation engine (the platform pick written into the template),
    and installing Parakeet here would replace it. TASK-1301 chose to show
    that default like any other (test_shipped_template_default_also_reports_
    as_a_current_default); reading the file makes the line real, not new.
    """
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(tmp_path / "config.toml"))
    fresh = install_config_source(monkeypatch)
    settings = fresh.load_settings(force_reload=True)
    platform_pick = fresh._default_stt_provider_for_platform()
    step = _step(_wizard(_LiveWizard, settings, rerun=False))

    assert step._prefill_status_text() == (
        f"Currently configured: {platform_pick} — installing or activating "
        "here will switch your default to Parakeet v2 (English, INT8)."
    )


@pytest.mark.asyncio
async def test_the_mounted_step_shows_the_saved_default_and_the_gguf(
    restarted_settings,
) -> None:
    step = _step(_wizard(SimpleNamespace, restarted_settings))
    async with _Host(step).run_test(size=(120, 50)) as pilot:
        await pilot.pause()
        prefill = str(step.query_one("#setup-speech-prefill", Static).render())
        gguf = str(step.query_one("#setup-speech-transcribe-cpp-status", Static).render())

    assert prefill.startswith("Already your default:"), prefill
    assert gguf == "Existing local transcribe.cpp GGUF configured."


@pytest.mark.parametrize(
    ("model_id", "language", "precision", "label"),
    [
        ("nemo-parakeet-tdt-0.6b-v3", "de", "f32", "Parakeet v3 (German, F32)"),
        ("nemo-parakeet-tdt-0.6b-v2", "en", "int8", "Parakeet v2 (English, INT8)"),
        ("nemo-parakeet-tdt-0.6b-v3", "de", "", "Parakeet v3 (German)"),
        ("someone-elses-parakeet", "xx", "f32", "someone-elses-parakeet (xx, F32)"),
    ],
    ids=["v3-german-f32", "v2-english-int8", "no-saved-precision", "unknown-model"],
)
def test_the_saved_default_and_the_pick_share_one_name(
    model_id, language, precision, label
) -> None:
    """Code review 2026-11-28: the warning named one model two ways.

    "Your default is nemo-parakeet-tdt-0.6b-v3 (de, F32) — installing or
    activating Parakeet v3 (German, INT8) here will replace it." Both halves
    now come from ``parakeet_label``; a model id outside the curated two is
    named as saved.
    """
    from tldw_chatbook.UI.Wizards import first_run_speech_step_state as speech_state

    assert speech_state.parakeet_label(model_id, language, precision) == label


def test_the_step_names_its_pick_with_the_same_label(restarted_settings) -> None:
    step = _step(_wizard(SimpleNamespace, restarted_settings))
    step._selected_language, step._selected_precision = "de", "int8"

    assert step._model_label() == "Parakeet v3 (German, INT8)"


def test_parakeet_to_parakeet_switch_offers_use_as_default_when_artifact_already_active(
    restarted_settings,
) -> None:
    step = _step(_wizard(SimpleNamespace, restarted_settings), runtime=True)
    step._selected_language = "fr"
    step._installed_active = lambda: True  # type: ignore[method-assign]

    assert step._use_as_default_offer() is True
    assert step._prefill_status_text() == (
        "Your default is Parakeet v3 (German, F32) — choose "
        '"Use Parakeet v3 (French, F32) as my default" below to switch.'
    )
