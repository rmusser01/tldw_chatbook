"""Privacy and Start equivalence for the side-effect-free launch projection."""

from __future__ import annotations

import builtins
import importlib
import os
import shlex
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace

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
from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
    server_lifecycle,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    GGUFSourceMode,
    GGUFSourceSelection,
)
from tldw_chatbook.LLM_Management import snapshot_settings
from tldw_chatbook.LLM_Management.llamacpp_profiles import LlamaCppTuning


def _preview_module():
    return importlib.import_module(
        "tldw_chatbook.LLM_Management.llamacpp_launch_preview"
    )


def test_preview_keeps_defaults_and_typed_options_equivalent_to_actual_argv():
    preview = _preview_module()
    options = preview.prepare_launch_options(
        "",
        "",
        '--mmproj "/private/projector name.gguf" --threads=6',
        LlamaCppTuning(context_size=4096, gpu_layers=-1),
        snapshots_enabled=False,
        environment={},
    )
    assert (options.host, options.port) == ("127.0.0.1", "8080")
    assert options.additional_args == (
        "--ctx-size",
        "4096",
        "--n-gpu-layers",
        "-1",
        "--mmproj",
        "/private/projector name.gguf",
        "--threads=6",
    )
    command = events._build_gguf_server_command(
        "llamacpp",
        "/private/runtime",
        Path("/private/model.gguf"),
        options.host,
        options.port,
        options.additional_args,
    )
    assert command == [
        "/private/runtime",
        "--model",
        "/private/model.gguf",
        "--alias",
        "chatbook-llamacpp",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--ctx-size",
        "4096",
        "--n-gpu-layers",
        "-1",
        "--mmproj",
        "/private/projector name.gguf",
        "--threads=6",
    ]
    assert "--ctx-size 4096" in options.preview
    assert "--n-gpu-layers -1" in options.preview
    assert "runtime defaults" in options.preview
    assert "not a shell command" in options.preview
    assert "checked at Start" in options.preview
    assert "--threads" not in options.preview
    assert "/private" not in repr(options)


@pytest.mark.parametrize(
    "raw",
    [
        "--api-key SECRET_TOKEN --mmproj /private/projector.gguf",
        "--api-key=SECRET_TOKEN --mmproj=/private/projector.gguf",
        "--unknown-SECRET_TOKEN=/private/projector.gguf",
        '--chat-template "--threads SECRET_TOKEN"',
        "--threads=SECRET_TOKEN",
        '--api-key "--slots"',
    ],
)
def test_every_expert_token_is_hidden_even_when_it_looks_like_a_typed_flag(raw):
    preview = _preview_module()
    options = preview.prepare_launch_options(
        "127.0.0.1",
        "9099",
        raw,
        LlamaCppTuning(),
        snapshots_enabled=False,
        environment={},
    )
    assert options.additional_args == tuple(shlex.split(raw))
    for surface in (options.preview, repr(options)):
        assert "SECRET_TOKEN" not in surface
        assert "/private" not in surface
        assert "--api-key" not in surface
        assert "--mmproj" not in surface
        assert "--threads" not in surface
        assert "--slots" not in surface
    assert "hidden" in options.preview


@pytest.mark.parametrize(
    "host,port,raw,tuning,enabled,environment",
    [
        ("127.0.0.1", "8080", '--api-key "SECRET_TOKEN', LlamaCppTuning(), False, {}),
        (
            "127.0.0.1",
            "8080",
            "--ctx-size=8192",
            LlamaCppTuning(context_size=4096),
            False,
            {},
        ),
        ("127.0.0.1", "8080", "--alias=SECRET_TOKEN", LlamaCppTuning(), False, {}),
        (
            "127.0.0.1",
            "8080",
            "--models-dir=/private/models",
            LlamaCppTuning(),
            False,
            {},
        ),
        (
            "127.0.0.1",
            "8080",
            "--slot-save-path=/private/slots",
            LlamaCppTuning(),
            True,
            {},
        ),
        ("127.0.0.1", "8080", "--no-slots", LlamaCppTuning(), True, {}),
        (
            "127.0.0.1",
            "8080",
            "",
            LlamaCppTuning(),
            True,
            {"LLAMA_ARG_ENDPOINT_SLOTS": "SECRET_TOKEN"},
        ),
        (
            "127.0.0.1",
            "8080",
            "",
            LlamaCppTuning(),
            True,
            {"LLAMA_ARG_SLOT_SAVE_PATH": "/private/slots"},
        ),
        ("SECRET_TOKEN", "8080", "", LlamaCppTuning(), False, {}),
        ("fe80::1%SECRET_TOKEN", "8080", "", LlamaCppTuning(), False, {}),
        ("127.0.0.1", "SECRET_TOKEN", "", LlamaCppTuning(), False, {}),
        ("127.0.0.1", "0", "", LlamaCppTuning(), False, {}),
        ("127.0.0.1", "8080", "SECRET_TOKEN" * 10000, LlamaCppTuning(), False, {}),
    ],
)
def test_invalid_options_raise_only_bounded_recoverable_messages(
    host, port, raw, tuning, enabled, environment
):
    preview = _preview_module()
    with pytest.raises(preview.LlamaCppLaunchValidationError) as caught:
        preview.prepare_launch_options(
            host, port, raw, tuning, snapshots_enabled=enabled, environment=environment
        )
    assert 0 < len(str(caught.value)) < 300
    assert "SECRET_TOKEN" not in repr(caught.value)
    assert "/private" not in repr(caught.value)


def test_snapshot_preview_is_conditional_and_pure(monkeypatch):
    preview = _preview_module()
    # Import before guarding file access: the preparation itself must be pure.
    import tldw_chatbook.LLM_Management.snapshot_admission  # noqa: F401

    def forbidden(*args, **kwargs):
        pytest.fail("Launch preview attempted an external side effect")

    with monkeypatch.context() as patch:
        for owner, name in (
            (builtins, "open"),
            (os, "open"),
            (Path, "stat"),
            (Path, "mkdir"),
            (socket, "socket"),
            (subprocess, "Popen"),
            (events, "acquire_managed_gguf"),
            (events, "reserve_server_launch"),
        ):
            patch.setattr(owner, name, forbidden)
        options = preview.prepare_launch_options(
            "localhost",
            "09099",
            '--api-key "--slots"',
            LlamaCppTuning(),
            snapshots_enabled=True,
            environment={},
        )
    assert options.port == "9099"
    assert "conditional" in options.preview.lower()
    assert "--slots --slot-save-path <private directory>" in options.preview
    assert options.additional_args == ("--api-key", "--slots")


def _start_fixture(tmp_path, *, raw="", host="", port="", tuning=None):
    executable = tmp_path / "PRIVATE_EXECUTABLE"
    executable.touch()
    model = tmp_path / "PRIVATE_MODEL.gguf"
    _write_sparse_gguf(model)
    window = _Window(
        {
            "#llamacpp-exec-path": _InputWidget(value=str(executable)),
            "#llamacpp-host": _InputWidget(value=host),
            "#llamacpp-port": _InputWidget(value=port),
            "#llamacpp-additional-args": _InputWidget(value=raw),
            "#llamacpp-log-output": _LogWidget(),
        }
    )
    window.gguf_source_snapshot = lambda _provider: GGUFSourceSelection(
        GGUFSourceMode.EXTERNAL, external_path=model
    )
    window.llamacpp_tuning = lambda: tuning or LlamaCppTuning()
    return window, _App()


@pytest.mark.parametrize(
    "raw,host,port,enabled,environment",
    [
        ('--api-key "SECRET_TOKEN', "", "", False, {}),
        ("--alias=SECRET_TOKEN", "", "", False, {}),
        ("--ctx-size=32", "", "", False, {}),
        ("--slots", "", "", True, {}),
        ("", "", "", True, {"LLAMA_ARG_SLOT_SAVE_PATH": "/private/slots"}),
        ("", "SECRET_TOKEN", "", False, {}),
        ("", "", "65536", False, {}),
    ],
)
async def test_start_matches_preview_errors_before_source_checks_or_worker(
    monkeypatch, tmp_path, raw, host, port, enabled, environment
):
    preview = _preview_module()
    tuning = LlamaCppTuning(context_size=4096)
    window, app = _start_fixture(tmp_path, raw=raw, host=host, port=port, tuning=tuning)
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: snapshot_settings.SnapshotPreferences(enabled=enabled),
    )
    monkeypatch.setattr(events.os, "environ", environment)
    with pytest.raises(preview.LlamaCppLaunchValidationError) as expected:
        preview.prepare_launch_options(
            host, port, raw, tuning, snapshots_enabled=enabled, environment=environment
        )
    monkeypatch.setattr(
        events,
        "_source_snapshot",
        lambda *args: pytest.fail("Invalid options reached source validation"),
    )
    await events.handle_start_llamacpp_server_button_pressed(
        window, app, Button.Pressed(Button("Start"))
    )
    assert app.notifications == [(str(expected.value), "error")]
    assert not app.workers
    assert not app._llm_server_launch_claims


@pytest.mark.parametrize("snapshot_active", [False, True])
async def test_start_freezes_safe_actual_launch_after_snapshot_admission(
    monkeypatch, tmp_path, snapshot_active
):
    monkeypatch.setattr(
        "tldw_chatbook.config.get_user_data_dir",
        lambda: tmp_path,
    )
    preview = _preview_module()
    tuning = LlamaCppTuning(context_size=4096)
    raw = '--api-key=SECRET_TOKEN --mmproj="/private/projector path.gguf"'
    window, app = _start_fixture(tmp_path, raw=raw, tuning=tuning)
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: snapshot_settings.SnapshotPreferences(enabled=True),
    )
    monkeypatch.setattr(events.os, "environ", {})
    monkeypatch.setattr(events, "_preflight_llamacpp_listener", lambda *_args: None)
    captured = []

    def prepare(_app, command, claim, environment=None):
        if snapshot_active:
            claim._snapshot_context = server_lifecycle.SnapshotLaunchContext(
                SimpleNamespace(disabled_reason=None), Path("/private/snapshots")
            )
            return [*command, "--slots", "--slot-save-path", "/private/snapshots/"], {}
        claim._snapshot_context = server_lifecycle.SnapshotLaunchContext(
            SimpleNamespace(disabled_reason="SECRET_TOKEN"), None
        )
        return command, {}

    monkeypatch.setattr(events, "_prepare_snapshot_launch", prepare)
    monkeypatch.setattr(
        events,
        "run_server_subprocess",
        lambda _app, _provider, command, *args, **kwargs: (
            captured.append(command) or "captured"
        ),
    )
    await events.handle_start_llamacpp_server_button_pressed(
        window, app, Button.Pressed(Button("Start"))
    )
    claim = server_lifecycle.current_server_claim(app, "llamacpp")
    expected = preview.prepare_launch_options(
        "", "", raw, tuning, snapshots_enabled=True, environment={}
    )
    assert claim._launch_preview == expected.preview
    work, _ = app.workers[0]
    assert work() == "captured"
    assert "conditional" not in claim._launch_preview.lower()
    assert (
        "--slots --slot-save-path <private directory>" in claim._launch_preview
    ) is snapshot_active
    assert "--api-key=SECRET_TOKEN" in captured[0]
    assert "--mmproj=/private/projector path.gguf" in captured[0]
    assert ("--slots" in captured[0]) is snapshot_active
    assert captured[0][captured[0].index("--ctx-size") + 1] == "4096"
    assert "SECRET_TOKEN" not in claim._launch_preview
    assert "/private" not in claim._launch_preview
    assert "PRIVATE_" not in claim._launch_preview
    assert claim._launch_preview not in repr(claim)
    assert server_lifecycle.release_server_claim(app, "llamacpp", claim)


def test_runtime_aware_tuning_distinguishes_absence_from_unknown():
    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import ProbeEvidence
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRef, RuntimeView

    preview = _preview_module()
    ref = RuntimeRef(
        runtime_id="d5120a91-08b0-4dfa-80cc-70d01881f868",
        fingerprint="e" * 64,
    )
    tuning = LlamaCppTuning(context_size=1024)

    def options(runtime, expert="", tuning=tuning, device=None, environment=None):
        return preview.prepare_launch_options(
            "",
            "",
            expert,
            tuning,
            snapshots_enabled=False,
            environment=environment or {},
            runtime=preview.RuntimeLaunchDraft(
                runtime,
                ProbeEvidence(ref, devices=("CUDA0",)),
                device,
            ),
        )

    old = RuntimeView(ref, "executable", "b2", ("-c", "--help"), flags_complete=True)
    assert options(old).additional_args == ("-c", "1024")
    with pytest.raises(
        preview.LlamaCppLaunchValidationError, match="does not advertise --threads"
    ):
        options(old, tuning=LlamaCppTuning(threads=8))

    partial = RuntimeView(ref, "executable", "b3", ("--help", "--device"))
    with pytest.raises(
        preview.LlamaCppLaunchValidationError, match="unknown.*--ctx-size"
    ):
        options(partial)
    expert = options(partial, expert="-c 1024", tuning=LlamaCppTuning())
    assert expert.additional_args == ("-c", "1024")

    chosen = options(partial, tuning=LlamaCppTuning(), device="CUDA0")
    assert chosen.additional_args == ("--device", "CUDA0")
    assert chosen.runtime_ref == ref
    assert "--device <selected device>" in chosen.preview
    assert "CUDA0" not in chosen.preview
    for expert_text in (
        "--device CUDA1",
        "-dev=CUDA1",
        "--list_devices",
        "--rpc=localhost:50052",
        "--main_gpu 1",
        "-ot tensors=CUDA1",
        "--override-tensor=tensors=CUDA1",
    ):
        with pytest.raises(preview.LlamaCppLaunchValidationError, match="conflict"):
            options(
                partial, expert=expert_text, tuning=LlamaCppTuning(), device="CUDA0"
            )
    for key in (
        "LLAMA_ARG_DEVICE",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "GGML_VK_VISIBLE_DEVICES",
        "ONEAPI_DEVICE_SELECTOR",
        "LLAMA_ARG_RPC",
        "LLAMA_ARG_OVERRIDE_TENSOR",
        "GGML_OPENCL_DEVICE",
    ):
        with pytest.raises(preview.LlamaCppLaunchValidationError, match="conflict"):
            options(
                partial,
                tuning=LlamaCppTuning(),
                device="CUDA0",
                environment={key: "value"},
            )
    with pytest.raises(
        preview.LlamaCppLaunchValidationError, match="does not advertise --device"
    ):
        options(old, expert="--device CUDA0", tuning=LlamaCppTuning())
    assert options(
        partial, expert="-dev CUDA0", tuning=LlamaCppTuning()
    ).additional_args == ("-dev", "CUDA0")
    with pytest.raises(preview.LlamaCppLaunchValidationError, match="available"):
        options(partial, tuning=LlamaCppTuning(), device="CUDA7")

    legacy_flash = RuntimeView(
        ref,
        "executable",
        "b2",
        ("--help", "--flash-attn"),
        flags_complete=True,
        flash_attention_values=False,
    )
    with pytest.raises(
        preview.LlamaCppLaunchValidationError,
        match="does not support the on/off/auto form",
    ):
        options(legacy_flash, tuning=LlamaCppTuning(flash_attention="on"))
    assert options(
        legacy_flash, expert="--flash-attn", tuning=LlamaCppTuning()
    ).additional_args == ("--flash-attn",)

    modern_flash = RuntimeView(
        ref,
        "executable",
        "b3",
        ("--help", "--flash-attn"),
        flags_complete=True,
        flash_attention_values=True,
    )
    assert options(
        modern_flash, tuning=LlamaCppTuning(flash_attention="on")
    ).additional_args == ("--flash-attn", "on")


@pytest.mark.parametrize("still_available", [True, False])
async def test_start_rechecks_selected_device_before_handing_off_to_server(
    monkeypatch, tmp_path, still_available
):
    monkeypatch.setattr(
        "tldw_chatbook.config.get_user_data_dir",
        lambda: tmp_path,
    )
    import sys
    from threading import Event

    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    preview = _preview_module()
    available = tmp_path / "available"
    available.touch()
    probe_calls = tmp_path / "device-checks"
    native = tmp_path / "fixture-server"
    native.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "if sys.argv[1] == '--version': print('version: 42')\n"
        "elif sys.argv[1] == '--help':\n"
        "    print('----- common params -----\\n--help  Help\\n"
        "--device DEVICE  Device\\n--list-devices  Devices\\n-c CTX  Context')\n"
        "elif sys.argv[1] == '--list-devices':\n"
        f"    with pathlib.Path({str(probe_calls)!r}).open('a') as log: log.write('check\\n')\n"
        "    print('Available devices:')\n"
        f"    if pathlib.Path({str(available)!r}).exists(): print('  CUDA0: Device')\n"
        "else: raise SystemExit(2)\n"
    )
    native.chmod(0o700)
    repo = RuntimeRepository(tmp_path / "runtimes")
    ref = repo.register_custom(native, expected_revision=0)
    repo.select_next(ref, expected_revision=1)
    evidence = probe_runtime(repo, ref, Event(), expected_revision=2)
    draft = preview.RuntimeLaunchDraft(repo.load().records[0], evidence, "CUDA0")
    assert evidence.devices == ("CUDA0",)
    if not still_available:
        available.unlink()
    window, app = _start_fixture(tmp_path, tuning=LlamaCppTuning(context_size=1024))
    window.llamacpp_runtime_controls = lambda: SimpleNamespace(
        repository=repo, launch_draft=lambda: draft
    )
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: snapshot_settings.SnapshotPreferences(enabled=False),
    )
    # Hosted Python exports LD_LIBRARY_PATH. This test exercises a clean
    # launch and a device disappearing between the two runtime probes.
    for key in tuple(os.environ):
        if (
            key in preview._DEVICE_ENV_OPTIONS
            or key.startswith(preview._DEVICE_ENV_PREFIXES)
            or key.endswith("_VISIBLE_DEVICES")
        ):
            monkeypatch.delenv(key)
    monkeypatch.setattr(events, "_preflight_llamacpp_listener", lambda *_args: None)
    commands = []
    monkeypatch.setattr(
        events,
        "run_server_subprocess",
        lambda *args, **_kwargs: commands.append(args[2]),
    )
    await events.handle_start_llamacpp_server_button_pressed(
        window, app, Button.Pressed(Button("Start"))
    )
    claim = server_lifecycle.current_server_claim(app, "llamacpp")
    assert claim is not None, app.notifications
    assert claim._runtime_ref == ref
    assert "-c 1024 --device <selected device>" in claim._launch_preview
    assert "CUDA0" not in claim._launch_preview
    worker, _ = app.workers[0]
    result = worker()
    assert probe_calls.read_text().splitlines() == ["check", "check"], (
        result,
        app.destination.state_changes,
    )
    if still_available:
        assert commands[0][0] == str(native)
        assert commands[0][-4:] == ["-c", "1024", "--device", "CUDA0"]
        assert server_lifecycle.release_server_claim(app, "llamacpp", claim)
    else:
        assert result == "llamacpp source preparation failed"
        assert not commands
        assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    assert not list((repo.root / "claims").glob("*.json"))


def _typed_external_projector(path: Path):
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_projector_sources import (
        ProjectorMode,
        ProjectorSelection,
    )
    from tldw_chatbook.Model_Artifacts.gguf_admission import GGUFSourceIdentity

    return ProjectorSelection(
        ProjectorMode.EXTERNAL,
        external_path=path,
        external_stamp=GGUFSourceIdentity(1, 2, 0o100600, 1024, 15, 15),
    )


@pytest.mark.parametrize(
    "expert,environment",
    [
        ('-mm "/private/raw file.gguf"', {}),
        ('--mmproj="/private/raw file.gguf"', {}),
        ("-mmu https://example.invalid/projector.gguf", {}),
        ("--mmproj_url=https://example.invalid/projector.gguf", {}),
        ("--mmproj-auto=on", {}),
        ("--no_mmproj", {}),
        ("--no-mmproj-auto", {}),
        ("--models_preset=/private/preset.ini", {}),
        ("--vision-gemma-4b-default", {}),
        ("", {"LLAMA_ARG_MMPROJ": "/private/projector.gguf"}),
        ("", {"LLAMA_ARG_MMPROJ_URL": "https://example.invalid/projector.gguf"}),
        ("", {"LLAMA_ARG_MMPROJ_AUTO": "0"}),
        ("", {"LLAMA_ARG_HF_REPO": "owner/repo"}),
        ("", {"LLAMA_ARG_MODELS_PRESET": "/private/preset.ini"}),
    ],
)
def test_typed_projector_refuses_competing_sources(expert, environment):
    preview = _preview_module()
    with pytest.raises(
        preview.LlamaCppLaunchValidationError, match="Projector selection conflicts"
    ) as caught:
        preview.prepare_launch_options(
            "",
            "",
            expert,
            LlamaCppTuning(),
            snapshots_enabled=False,
            environment=environment,
            projector=_typed_external_projector(Path("/private/typed.gguf")),
        )
    assert "/private" not in str(caught.value)
    assert "example.invalid" not in str(caught.value)


def test_typed_projector_redacts_path_and_uses_an_advertised_flag():
    from uuid import uuid4

    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRef, RuntimeView

    preview = _preview_module()
    projector = _typed_external_projector(Path("/private/typed projector.gguf"))
    ref = RuntimeRef(runtime_id=str(uuid4()), fingerprint="a" * 64)
    runtime = RuntimeView(ref, "executable", "b2", ("-mm",), flags_complete=True)
    options = preview.prepare_launch_options(
        "",
        "",
        "--mmproj-device none --no-mmproj-offload",
        LlamaCppTuning(),
        snapshots_enabled=False,
        environment={},
        runtime=preview.RuntimeLaunchDraft(runtime),
        projector=projector,
    )
    assert options.projector is projector and options.projector_flag == "-mm"
    assert "-mm <projector>" in options.preview
    assert "External GGUF" in options.preview
    assert "/private" not in options.preview + repr(options)
    assert options.additional_args == ("--mmproj-device", "none", "--no-mmproj-offload")
    unavailable = RuntimeView(ref, "executable", "b2", ("--help",), flags_complete=True)
    with pytest.raises(
        preview.LlamaCppLaunchValidationError,
        match="does not advertise a local projector",
    ):
        preview.prepare_launch_options(
            "",
            "",
            "",
            LlamaCppTuning(),
            snapshots_enabled=False,
            environment={},
            runtime=preview.RuntimeLaunchDraft(unavailable),
            projector=projector,
        )


@pytest.mark.asyncio
async def test_start_uses_same_projector_conflict_before_reserving_claim(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: snapshot_settings.SnapshotPreferences(enabled=False),
    )
    executable = tmp_path / "llama-server"
    executable.touch()
    window = _Window(
        {
            "#llamacpp-exec-path": _InputWidget(value=str(executable)),
            "#llamacpp-host": _InputWidget(value="127.0.0.1"),
            "#llamacpp-port": _InputWidget(value="8001"),
            "#llamacpp-additional-args": _InputWidget(value="--no-mmproj-auto"),
            "#llamacpp-log-output": _LogWidget(),
        }
    )
    window.gguf_source_snapshot = lambda _provider: GGUFSourceSelection(
        GGUFSourceMode.EXTERNAL, external_path=tmp_path / "model.gguf"
    )
    window.llamacpp_projector_draft = lambda _source: (
        _typed_external_projector(tmp_path / "companion.gguf"),
        None,
    )
    app = _App()
    await events.handle_start_llamacpp_server_button_pressed(
        window, app, Button.Pressed(Button("Start"))
    )
    assert not app.workers
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    assert any("Projector selection conflicts" in text for text, _ in app.notifications)
