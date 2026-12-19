"""Typed one-Start fitting stays bound to the checked runtime and launch inputs."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest
from textual.widgets import Button

from Tests.LLM_Management.test_gguf_server_sources import (
    _App,
    _InputWidget,
    _LogWidget,
    _Window,
    _write_sparse_gguf,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
    llm_management_events as events,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events import server_lifecycle
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    GGUFSourceMode,
    GGUFSourceSelection,
    selected_gguf_identity,
)
from tldw_chatbook.LLM_Management import snapshot_settings
from tldw_chatbook.LLM_Management.llamacpp_diagnostics import DiagnosticSink
from tldw_chatbook.LLM_Management.llamacpp_fit import (
    _REVIEWED_BUNDLE_FINGERPRINT,
    REVIEWED_FIT_BUILD,
    FitLaunchDraft,
    requested_launch_settings,
)
from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
    LlamaCppLaunchValidationError,
    RuntimeLaunchDraft,
    prepare_launch_options,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import LlamaCppTuning
from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import (
    ProbeEvidence,
    _fit_capability,
    _help_flags,
    probe_runtime,
)
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeRef,
    RuntimeRegistryError,
    RuntimeRepository,
    RuntimeView,
    managed_launch_environment,
)
from tldw_chatbook.Model_Artifacts.gguf_admission import GGUFSourceIdentity

_HELP = (
    b"----- common params -----\n"
    b"--help  Usage\n"
    b"--device DEVICES  Devices\n"
    b"-c, --ctx-size N  Context\n"
)
_FIT_HELP = (
    b"-fit,  --fit [on|off]                   adjust unset settings\n"
    b"-fitt, --fit-target MiB0,MiB1,MiB2,...\n"
    b"-fitc, --fit-ctx N                     minimum context\n"
)


def _runtime(*, reviewed=True) -> RuntimeLaunchDraft:
    ref = RuntimeRef(
        runtime_id=str(uuid4()),
        fingerprint=_REVIEWED_BUNDLE_FINGERPRINT if reviewed else "a" * 64,
    )
    build = REVIEWED_FIT_BUILD if reviewed else "b42"
    output = (_HELP + _FIT_HELP, b"")
    flags, complete, flash = _help_flags(output)
    return RuntimeLaunchDraft(
        RuntimeView(ref, "executable", build, flags, complete, flash),
        ProbeEvidence(
            ref,
            build,
            flags=flags,
            flags_complete=complete,
            devices=("MTL0", "BLAS"),
            fit=_fit_capability(output, ref, build, ("MTL0", "BLAS")),
        ),
        device="MTL0",
    )


def _options(runtime, fit=None, *, expert="", environment=None, **overrides):
    return prepare_launch_options(
        "",
        "",
        expert,
        overrides.pop("tuning", LlamaCppTuning()),
        snapshots_enabled=False,
        environment=environment or {},
        runtime=runtime,
        fit=fit,
        **overrides,
    )


def _on(runtime, **options):
    return FitLaunchDraft(
        runtime.runtime.ref,
        "fit",
        model_identity=GGUFSourceIdentity(1, 2, 0o100600, 1024, 0, 0),
        **options,
    )


@pytest.mark.parametrize(
    "fit_help",
    [
        b"--fit  Bare mode flag\n",
        b"--fit MODE  Unknown modes\n",
        b"    --fit [on|off]  Described in wrapped text\n",
        b"--fit [on|off]  First form\n-fit  Conflicting form\n",
    ],
)
def test_bare_or_ambiguous_help_cannot_unlock_typed_fit(fit_help):
    runtime = _runtime()
    assert (
        _fit_capability(
            (_HELP + fit_help, b""), runtime.runtime.ref, REVIEWED_FIT_BUILD, ("MTL0",)
        )
        is None
    )


def test_positive_fit_forms_survive_capped_flag_list_and_hide_native_details():
    runtime = _runtime()
    many = b"".join(f"--filler-{i}  other options\n".encode() for i in range(320))
    output = (_HELP + many + _FIT_HELP, b"")
    flags, complete, _ = _help_flags(output)
    assert len(flags) == 256 and not complete
    available = _fit_capability(
        output, runtime.runtime.ref, REVIEWED_FIT_BUILD, ("MTL0", "BLAS")
    )
    assert available is not None
    assert available.flag == "--fit"
    assert available.context_flag == "--fit-ctx"
    assert available.target_flag == "--fit-target"
    assert available.supports_fit("MTL0")
    assert not available.supports_fit("BLAS")
    assert "MTL0" not in repr(available)


def test_default_manual_and_one_launch_fit_emit_only_verified_typed_choices():
    runtime = _runtime()
    baseline = _options(runtime)
    assert baseline.additional_args == ("--device", "MTL0")
    assert baseline.requested_settings.fit == "on"
    manual = _options(runtime, FitLaunchDraft(runtime.runtime.ref, "manual"))
    assert manual.additional_args[-2:] == ("--fit", "off")
    assert manual.requested_settings.fit == "off"
    fit = _on(runtime, minimum_context=512, headroom_mib=1024)
    options = _options(
        runtime,
        fit,
        tuning=LlamaCppTuning(context_size=1024),
        expert="--api-key PRIVATE_KEY",
    )
    assert options.additional_args == (
        "--ctx-size",
        "1024",
        "--device",
        "MTL0",
        "--fit",
        "on",
        "--no-mmproj",
        "--fit-ctx",
        "512",
        "--fit-target",
        "1024",
        "--api-key",
        "PRIVATE_KEY",
    )
    assert options.requested_settings.context_total == 1024
    assert options.requested_settings.gpu_layers is None
    assert options.requested_settings.fit == "on"
    assert "PRIVATE_KEY" not in options.preview
    assert "MTL0" not in options.preview
    assert _options(runtime) == baseline


def test_manual_requires_a_live_exact_probe_while_metal_fit_requires_pinned_bundle():
    runtime = _runtime(reviewed=False)
    manual = FitLaunchDraft(runtime.runtime.ref, "manual")
    assert _options(runtime, manual).additional_args[-2:] == ("--fit", "off")
    with pytest.raises(LlamaCppLaunchValidationError, match="checked Metal"):
        _options(runtime, _on(runtime))
    assert (
        _options(replace(runtime, observation=None, device=None)).additional_args == ()
    )
    with pytest.raises(LlamaCppLaunchValidationError, match="Check the selected"):
        _options(replace(runtime, observation=None, device=None), manual)
    with pytest.raises(LlamaCppLaunchValidationError, match="Check the selected"):
        _options(runtime, replace(manual, ref=_runtime().runtime.ref))


@pytest.mark.parametrize(
    ("expert", "environment", "match"),
    [
        ("-fit=off", {}, "conflicting fit"),
        ("--fit_target 33", {}, "conflicting fit"),
        ("-fitc 32", {}, "conflicting fit"),
        ("", {"LLAMA_ARG_FIT_CTX": "256"}, "conflicting fit"),
        ("/private/file", {}, "single-device text"),
        ("--models_preset /private/file", {}, "single-device text"),
        ("--mmproj /private/file", {}, "single-device text"),
        ("--spec-type draft-simple", {}, "single-device text"),
        ("", {"LLAMA_ARG_MMPROJ": "/private/file"}, "single-device text"),
        ("-c 128", {}, "exceeds the requested"),
        ("", {"LLAMA_ARG_CTX_SIZE": "128"}, "exceeds the requested"),
        ("--gpu-layers 0", {}, "positive GPU layers"),
    ],
)
def test_typed_fit_rejects_conflicts_or_incompatible_controls(
    expert, environment, match
):
    runtime = _runtime()
    with pytest.raises(LlamaCppLaunchValidationError, match=match) as error:
        _options(
            runtime,
            _on(runtime, minimum_context=512),
            expert=expert,
            environment=environment,
        )
    assert "/private" not in str(error.value)


def test_fit_checks_exact_child_env_and_optional_positive_syntax():
    runtime = _runtime()
    core = replace(runtime.observation.fit, context_flag=None)
    runtime = replace(runtime, observation=replace(runtime.observation, fit=core))
    sanitized = managed_launch_environment({"LLAMA_ARG_FIT": "off"})
    assert ("--fit", "on") == _options(
        runtime, _on(runtime), environment=sanitized
    ).additional_args[-3:-1]
    with pytest.raises(LlamaCppLaunchValidationError, match="minimum fit context"):
        _options(runtime, _on(runtime, minimum_context=256))


def test_requested_settings_ignore_expert_secret_values_and_ambiguous_amounts():
    result = requested_launch_settings(
        (
            "--api-key",
            "--ctx-size=PRIVATE",
            "--threads",
            "2",
            "-t",
            "4",
            "--parallel=2",
            "-ctv",
            "f16",
            "--gpu-layers=all",
        ),
        {"LLAMA_ARG_CTX_SIZE": "4096", "LLAMA_ARG_DEVICE": "PRIVATE"},
    )
    assert result.context_total == 4096
    assert result.threads is None
    assert result.slots == 2
    assert result.cache_type_v == "f16"
    assert result.gpu_layers == "all"
    assert result.device is None
    assert "PRIVATE" not in repr(result)


@pytest.mark.parametrize("action", ["start", "cancel", "changed_help"])
@pytest.mark.asyncio
async def test_start_consumes_only_admitted_fit_and_rechecks_help_on_worker(
    tmp_path, monkeypatch, action
):
    monkeypatch.setattr(
        "tldw_chatbook.config.get_user_data_dir",
        lambda: tmp_path,
    )
    repository = RuntimeRepository(tmp_path / "runtimes")
    target = tmp_path / "llama-server"
    help_enabled = tmp_path / "help-present"
    help_enabled.touch()
    target.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "if sys.argv[1] == '--version': print('version: 42')\n"
        "elif sys.argv[1] == '--help':\n"
        f"    print({_HELP.decode()!r}, end='')\n"
        f"    if pathlib.Path({str(help_enabled)!r}).exists():\n"
        f"        print({_FIT_HELP.decode()!r}, end='')\n"
    )
    target.chmod(0o700)
    ref = repository.register_custom(target, expected_revision=0)
    repository.select_next(ref, expected_revision=1)
    observation = probe_runtime(repository, ref, Event(), expected_revision=2)
    runtime = RuntimeLaunchDraft(repository.load().records[0], observation)
    fit = FitLaunchDraft(ref, "manual")
    model = tmp_path / "model.gguf"
    _write_sparse_gguf(model)
    selection = GGUFSourceSelection(GGUFSourceMode.EXTERNAL, external_path=model)
    app = _App()
    window = _Window(
        {
            "#llamacpp-exec-path": _InputWidget(),
            "#llamacpp-host": _InputWidget(),
            "#llamacpp-port": _InputWidget(),
            "#llamacpp-additional-args": _InputWidget(),
            "#llamacpp-log-output": _LogWidget(),
        }
    )
    window.gguf_source_snapshot = lambda _provider: selection
    window.llamacpp_runtime_controls = lambda: SimpleNamespace(
        repository=repository, launch_draft=lambda: runtime
    )
    window.llamacpp_fit_draft = lambda: fit
    consumed = []
    window.llamacpp_fit_admitted = lambda draft: consumed.append(
        (draft, len(app.workers))
    )
    monkeypatch.delenv("LLAMA_ARG_FIT", raising=False)
    monkeypatch.delenv("LLAMA_ARG_FIT_TARGET", raising=False)
    monkeypatch.delenv("LLAMA_ARG_FIT_CTX", raising=False)
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: snapshot_settings.SnapshotPreferences(enabled=False),
    )
    monkeypatch.setattr(events, "_preflight_llamacpp_listener", lambda *_args: None)
    commands = []

    def start_once(_app, _provider, command, _claim, _subprocess, **_kwargs):
        commands.append(command)
        return "llamacpp server exited (code=0)"

    monkeypatch.setattr(events, "run_server_subprocess", start_once)
    assert _options(runtime, fit).additional_args == ("--fit", "off")
    assert not consumed
    await events.handle_start_llamacpp_server_button_pressed(
        window, app, Button.Pressed(Button("Start"))
    )
    assert consumed == [(fit, 1)]
    claim = server_lifecycle.current_server_claim(app, "llamacpp")
    assert claim._fit_request == fit and claim._requested_settings.fit == "off"
    if action == "cancel":
        claim.cancel_event.set()
    elif action == "changed_help":
        help_enabled.unlink()
    worker, _ = app.workers[0]
    result = worker()
    if action == "start":
        assert len(commands) == 1 and commands[0][-2:] == ["--fit", "off"]
        assert server_lifecycle.release_server_claim(app, "llamacpp", claim)
    else:
        assert not commands and result.endswith(
            "cancelled" if action == "cancel" else "preparation failed"
        )
        assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    assert not list((repository.root / "claims").glob("*.json"))


def test_worker_refuses_to_fit_a_model_replaced_after_capture(tmp_path):
    model = tmp_path / "model.gguf"
    _write_sparse_gguf(model)
    selection = GGUFSourceSelection(GGUFSourceMode.EXTERNAL, external_path=model)
    identity = selected_gguf_identity(selection, lambda: None)
    events._check_launch_fit_model(model, identity)
    _write_sparse_gguf(model)
    with pytest.raises(RuntimeRegistryError, match="Check its model details"):
        events._check_launch_fit_model(model, identity)


@pytest.mark.skipif(os.name != "posix", reason="Uses a POSIX subprocess fixture.")
def test_failed_fit_launch_reports_oom_without_trying_other_settings(tmp_path):
    script = tmp_path / "fit-launch-fixture"
    starts = tmp_path / "starts"
    script.write_text(
        f"#!{sys.executable}\n"
        "from pathlib import Path\n"
        "import sys\n"
        "assert sys.argv[1:] == ['--fit', 'on']\n"
        f"with Path({str(starts)!r}).open('a') as count: count.write('fit\\n')\n"
        "print('model allocation failed: out of memory PRIVATE_INPUT', file=sys.stderr)\n"
        "raise SystemExit(3)\n"
    )
    script.chmod(0o700)
    app = _App()
    claim = server_lifecycle.reserve_server_launch(app, "llamacpp")
    claim._fit_request = _on(_runtime())
    sink = DiagnosticSink()
    assert server_lifecycle.run_server_subprocess(
        app,
        "llamacpp",
        [str(script), "--fit", "on"],
        claim,
        events.subprocess,
        diagnostics=sink,
    ).endswith("code=3)")
    assert starts.read_text().splitlines() == ["fit"]
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    assert any("Insufficient memory" in entry for entry in sink.snapshot())
    assert "PRIVATE_INPUT" not in repr(sink.snapshot())
