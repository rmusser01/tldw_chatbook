from __future__ import annotations

import asyncio
import builtins
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pytest
from textual.widgets import Button

from Tests.Model_Artifacts.gguf_test_helpers import BOOL, MetadataFixture, make_gguf
from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
    llm_management_events as events,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
    llm_management_events_mlx_lm as mlx_events,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
    llm_management_events_vllm as vllm_events,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events import server_lifecycle
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    GGUFSourceMode,
    GGUFSourceSelection,
    selected_gguf_identity,
)
from tldw_chatbook.LLM_Management.llamacpp_projector_sources import (
    ProjectorMode,
    ProjectorSelection,
    observe_external_projector,
)
from tldw_chatbook.Model_Artifacts import (
    ArtifactInUseError,
    ArtifactOperationLease,
    ArtifactRef,
    LeaseMode,
    ModelArtifactService,
)
from tldw_chatbook.Model_Artifacts.gguf_admission import OpenedLocalGGUF

REF = ArtifactRef("local-gguf-example", "sha256-abc", "q4-k-m")
INACTIVE_REF = ArtifactRef("inactive", "sha256-def", "q8-0")


class _Logger:
    def __init__(self) -> None:
        self.records: list[tuple[str, tuple[object, ...]]] = []

    def _record(self, message: str, args: tuple[object, ...]) -> None:
        self.records.append((message, args))

    def info(self, message: str, *args: object) -> None:
        self._record(message, args)

    def error(self, message: str, *args: object) -> None:
        self._record(message, args)

    def debug(self, message: str, *args: object) -> None:
        self._record(message, args)


class _Destination:
    is_mounted = True

    def __init__(self) -> None:
        self.state_changes: list[tuple[str, str | None]] = []

    def _handle_server_process_state_change(
        self,
        provider: str,
        status: str | None = None,
    ) -> None:
        self.state_changes.append((provider, status))


class _App:
    def __init__(self) -> None:
        self._llm_server_lifecycle_lock = threading.RLock()
        self._llm_server_launch_claims: dict[str, object] = {}
        self.llamacpp_server_process = None
        self.llamafile_server_process = None
        self.vllm_server_process = None
        self.mlx_server_process = None
        self.destination = _Destination()
        self.screen_stack = [type("Screen", (), {"llm_window": self.destination})()]
        self.loguru_logger = _Logger()
        self.notifications: list[tuple[str, str | None]] = []
        self.workers: list[tuple[Callable[[], str], dict[str, object]]] = []
        self.after_callback: Callable[[Any, tuple[Any, ...], Any], None] | None = None

    def call_from_thread(self, callback: Callable[..., Any], *args: Any) -> Any:
        result = callback(*args)
        if self.after_callback is not None:
            self.after_callback(callback, args, result)
        return result

    def notify(self, message: str, severity: str | None = None) -> None:
        self.notifications.append((message, severity))

    def run_worker(self, work: Callable[[], str], **kwargs: object) -> None:
        self.workers.append((work, kwargs))


class _Lease:
    def __init__(self) -> None:
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


class _Process:
    pid = 4242

    def __init__(self, *, stubborn: bool = False, returncode: int = 0) -> None:
        self.stubborn = stubborn
        self.returncode = returncode
        self.running = True

    def poll(self) -> int | None:
        return None if self.running else self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if timeout is not None and self.stubborn:
            raise subprocess.TimeoutExpired("PRIVATE_COMMAND", timeout)
        self.running = False
        return self.returncode

    def terminate(self) -> None:
        if not self.stubborn:
            self.running = False

    def kill(self) -> None:
        if not self.stubborn:
            self.running = False


class _BlockingProcess(_Process):
    def __init__(self) -> None:
        super().__init__()
        self.wait_started = threading.Event()
        self.finish_wait = threading.Event()

    def wait(self, timeout: float | None = None) -> int:
        if timeout is None:
            self.wait_started.set()
            assert self.finish_wait.wait(timeout=5)
            return self.returncode
        if self.running:
            raise subprocess.TimeoutExpired("PRIVATE_COMMAND", timeout)
        self.finish_wait.set()
        return self.returncode

    def terminate(self) -> None:
        self.running = False
        self.finish_wait.set()


class _Subprocess:
    DEVNULL = subprocess.DEVNULL

    def __init__(
        self,
        process: _Process | None = None,
        *,
        error: Exception | None = None,
        before_popen: Callable[[list[str]], None] | None = None,
    ) -> None:
        self.process = process
        self.error = error
        self.before_popen = before_popen
        self.commands: list[list[str]] = []

    def Popen(self, command: list[str], **kwargs: object) -> _Process:
        captured = list(command)
        self.commands.append(captured)
        if self.before_popen is not None:
            self.before_popen(captured)
        if self.error is not None:
            raise self.error
        assert self.process is not None
        return self.process


@dataclass
class _InputWidget:
    value: str = ""
    text: str = ""
    focused: bool = False

    def focus(self) -> None:
        self.focused = True


class _LogWidget:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def clear(self) -> None:
        self.lines.clear()

    def write(self, message: str) -> None:
        self.lines.append(message)


class _Window:
    def __init__(self, widgets: dict[str, object]) -> None:
        self.widgets = widgets
        self.synced: list[str] = []

    def query_one(self, selector: str, _widget_type: type[object]) -> object:
        return self.widgets[selector]

    def _sync_process_controls(self, provider: str) -> None:
        self.synced.append(provider)


def _write_sparse_gguf(path: Path) -> None:
    data = make_gguf(architecture="llama", name="External")
    with path.open("wb") as handle:
        handle.write(data)
        handle.seek(2 * 1024 * 1024)
        handle.write(b"\0")


def _selection(
    mode: GGUFSourceMode,
    *,
    external_path: Path | None = None,
    managed_ref: ArtifactRef | None = None,
) -> GGUFSourceSelection:
    return GGUFSourceSelection(
        mode=mode,
        managed_ref=managed_ref,
        external_path=external_path,
    )


def _reserve(
    app: _App,
    provider: str,
    selection: GGUFSourceSelection,
) -> server_lifecycle.ServerLaunchClaim:
    claim = server_lifecycle.reserve_server_launch(
        app,
        provider,
        authority=selection.authority,
    )
    assert claim is not None
    return claim


@pytest.mark.parametrize("stop_during_prepare", [False, True])
def test_snapshot_launch_prepares_private_directory_before_popen_and_preserves_lease(
    tmp_path, monkeypatch, stop_during_prepare
):
    from types import SimpleNamespace

    from tldw_chatbook.LLM_Management import snapshot_settings
    from tldw_chatbook.LLM_Management.snapshot_settings import SnapshotPreferences
    from tldw_chatbook.LLM_Management.snapshot_store import SnapshotStore

    model = tmp_path / "model.gguf"
    _write_sparse_gguf(model)
    runtime = tmp_path / "llama-server"
    runtime.write_bytes(b"runtime")
    store = SnapshotStore(tmp_path / "snapshots")
    app = _App()
    app.llamacpp_snapshot_service = SimpleNamespace(store=store)
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=REF)
    claim = _reserve(app, "llamacpp", selection)
    lease = _Lease()
    monkeypatch.setattr(events, "managed_service", lambda: object())
    monkeypatch.setattr(events, "acquire_managed_gguf", lambda *args: (model, lease))
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: SnapshotPreferences(enabled=True),
    )
    monkeypatch.setattr(
        events, "_snapshot_listener_exists", lambda url: False, raising=False
    )
    prepare = store.prepare_launch_directory
    directories = []

    def prepare_directory(launch_id):
        directory = prepare(launch_id)
        directories.append(directory)
        if stop_during_prepare:
            claim.cancel_event.set()
        return directory

    monkeypatch.setattr(store, "prepare_launch_directory", prepare_directory)
    calls = []

    def run(app, provider, command, captured_claim, subprocess_module, **kwargs):
        calls.append((command, kwargs))
        assert captured_claim is claim
        assert claim._resource is lease
        assert directories[0].is_dir()
        assert claim._snapshot_context.directory == directories[0]
        return "started"

    monkeypatch.setattr(events, "run_server_subprocess", run)
    events._run_gguf_server_worker(
        app,
        "llamacpp",
        str(runtime),
        "127.0.0.1",
        "8080",
        (
            "--ctx-size",
            "4096",
            "--flash-attn",
            "off",
            "--fit",
            "off",
            "--device",
            "none",
            "--n-gpu-layers",
            "0",
            "--no-mmproj",
        ),
        selection,
        claim,
    )
    assert len(directories) == 1
    if stop_during_prepare:
        assert calls == []
        assert lease.close_count == 1
    else:
        command, kwargs = calls[0]
        assert command.count("--slots") == command.count("--slot-save-path") == 1
        assert (
            command[command.index("--slot-save-path") + 1]
            == str(directories[0]) + os.sep
        )
        assert kwargs["private_umask"] == 0o077
        assert kwargs["env"] is not os.environ
        assert lease.close_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host,arguments,environment,reason",
    [
        ("127.0.0.1", ("--ssl-key-file", "/private/key"), {}, "TLS"),
        ("127.0.0.1", ("--api-prefix=/private-api",), {}, "API prefix"),
        ("0.0.0.0", (), {}, "loopback"),
        ("127.0.0.1", (), {"LLAMA_ARG_SSL_CERT_FILE": "/private/cert"}, "TLS"),
        ("127.0.0.1", (), {"LLAMA_ARG_API_PREFIX": "/private-api"}, "API prefix"),
        ("127.0.0.1", (), {"LLAMA_ARG_MODELS_DIR": "/private/models"}, "Router"),
    ],
)
async def test_snapshot_unsupported_management_preserves_ordinary_launch(
    tmp_path, monkeypatch, host, arguments, environment, reason
):
    from types import SimpleNamespace

    from tldw_chatbook.LLM_Management import snapshot_service, snapshot_settings
    from tldw_chatbook.LLM_Management.snapshot_settings import SnapshotPreferences

    model = tmp_path / "model.gguf"
    _write_sparse_gguf(model)
    app = _App()
    owner = snapshot_service.LlamaCppSnapshotService(
        None, lambda claim: server_lifecycle.snapshot_claim_is_live(app, claim)
    )
    app.llamacpp_snapshot_service = owner
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: SnapshotPreferences(enabled=True),
    )
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        events,
        "_snapshot_listener_exists",
        lambda url: pytest.fail("Disabled management must not probe"),
    )
    monkeypatch.setattr(
        snapshot_service,
        "SnapshotClient",
        lambda descriptor: pytest.fail("Disabled management has no client"),
    )
    selection = _selection(GGUFSourceMode.EXTERNAL, external_path=model)
    claim = _reserve(app, "llamacpp", selection)
    captured = []

    def run(app, provider, command, captured_claim, subprocess_module, **kwargs):
        captured.append((command, kwargs))
        assert server_lifecycle.publish_server_process(
            app, provider, captured_claim, SimpleNamespace(poll=lambda: None)
        )
        return "started"

    monkeypatch.setattr(events, "run_server_subprocess", run)
    try:
        result = events._run_gguf_server_worker(
            app,
            "llamacpp",
            "/ordinary/llama-server",
            host,
            "8080",
            arguments,
            selection,
            claim,
        )
        assert result == "started"
        command, options = captured[0]
        assert command == [
            "/ordinary/llama-server",
            "--model",
            str(model),
            "--alias",
            "chatbook-llamacpp",
            "--host",
            host,
            "--port",
            "8080",
            *arguments,
        ]
        assert "env" not in options and "private_umask" not in options
        assert claim._snapshot_context.directory is None
        await owner.refresh()
        assert reason in owner.view().disabled_reason
        assert "/private/" not in repr(owner.view())
        assert "/private/" not in repr(app.loguru_logger.records)
    finally:
        await owner.shutdown()


@pytest.mark.parametrize(
    "arguments,environment",
    [
        (("--slots",), {}),
        (("--no-slots",), {}),
        (("--slot-save-path=/private/slots",), {}),
        ((), {"LLAMA_ARG_SLOT_SAVE_PATH": "/private/slots"}),
        ((), {"LLAMA_ARG_ENDPOINT_SLOTS": "0"}),
    ],
)
def test_snapshot_owned_options_fail_even_after_unsupported_transport(
    monkeypatch, arguments, environment
):
    from types import SimpleNamespace

    from tldw_chatbook.LLM_Management import snapshot_settings
    from tldw_chatbook.LLM_Management.snapshot_models import SnapshotError
    from tldw_chatbook.LLM_Management.snapshot_settings import SnapshotPreferences

    app = _App()
    app.llamacpp_snapshot_service = SimpleNamespace(store=None)
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: SnapshotPreferences(enabled=True),
    )
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    claim = server_lifecycle.ServerLaunchClaim("llamacpp")
    with pytest.raises(SnapshotError) as caught:
        events._prepare_snapshot_launch(
            app, ["llama-server", "--ssl-key-file", "/private/key", *arguments], claim
        )
    assert caught.value.code == "snapshot_owned_options"
    assert "slot" in events._gguf_server_source_failure_message(caught.value).lower()
    assert claim._snapshot_context is None


@pytest.mark.parametrize("unsupported", [False, True])
@pytest.mark.parametrize(
    "arguments",
    [
        ("--api-key", "--slots"),
        ("--api-key=--slots",),
        ("--reverse-prompt", "--no-slots"),
        ("--reverse-prompt=--no-slots",),
        ("-r", "--slot-save-path=/private/value"),
    ],
)
def test_snapshot_flag_looking_values_are_not_owned_options(
    tmp_path, monkeypatch, arguments, unsupported
):
    from types import SimpleNamespace

    from tldw_chatbook.LLM_Management import snapshot_settings
    from tldw_chatbook.LLM_Management.snapshot_settings import SnapshotPreferences
    from tldw_chatbook.LLM_Management.snapshot_store import SnapshotStore

    model, runtime = tmp_path / "model.gguf", tmp_path / "llama-server"
    model.write_bytes(b"model")
    runtime.write_bytes(b"runtime")
    store = SnapshotStore(tmp_path / "snapshots")
    app = _App()
    app.llamacpp_snapshot_service = SimpleNamespace(store=store)
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: SnapshotPreferences(enabled=True),
    )
    probes = []
    monkeypatch.setattr(
        events, "_snapshot_listener_exists", lambda url: probes.append(url) or False
    )
    prefix = ["--ssl-key-file", "/private/key"] if unsupported else []
    command = [str(runtime), "--model", str(model), *prefix, *arguments]
    claim = server_lifecycle.ServerLaunchClaim("llamacpp")
    prepared, options = events._prepare_snapshot_launch(app, command, claim)
    assert prepared[: len(command)] == command
    if unsupported:
        assert prepared == command and options == {}
        assert probes == []
        assert claim._snapshot_context.directory is None
        assert "TLS" in claim._snapshot_context.descriptor.disabled_reason
    else:
        assert prepared[len(command) : 2 + len(command)] == [
            "--slots",
            "--slot-save-path",
        ]
        assert len(probes) == 1
        assert claim._snapshot_context.directory.is_dir()


def test_snapshot_unknown_arity_preserves_ordinary_command_without_guessing(
    monkeypatch,
):
    from types import SimpleNamespace

    from tldw_chatbook.LLM_Management import snapshot_settings
    from tldw_chatbook.LLM_Management.snapshot_settings import SnapshotPreferences

    app = _App()
    app.llamacpp_snapshot_service = SimpleNamespace(store=None)
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: SnapshotPreferences(enabled=True),
    )
    monkeypatch.setattr(
        events,
        "_snapshot_listener_exists",
        lambda url: pytest.fail("Unknown arity must disable management"),
    )
    command = ["llama-server", "--future-option", "--slots"]
    claim = server_lifecycle.ServerLaunchClaim("llamacpp")
    prepared, options = events._prepare_snapshot_launch(app, command, claim)
    assert prepared == command and options == {}
    assert claim._snapshot_context.directory is None
    assert claim._snapshot_context.descriptor.disabled_reason is not None


def test_snapshot_disabled_next_launch_omits_all_snapshot_setup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tldw_chatbook.LLM_Management import snapshot_settings
    from tldw_chatbook.LLM_Management.snapshot_settings import SnapshotPreferences

    model = tmp_path / "model.gguf"
    _write_sparse_gguf(model)
    app = _App()
    app.llamacpp_snapshot_service = SimpleNamespace(store=None)
    selection = _selection(GGUFSourceMode.EXTERNAL, external_path=model)
    claim = _reserve(app, "llamacpp", selection)
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: SnapshotPreferences(enabled=False),
    )
    monkeypatch.setattr(
        events,
        "_snapshot_listener_exists",
        lambda url: pytest.fail("Disabled next launch must not probe"),
    )
    captured = []
    monkeypatch.setattr(
        events,
        "run_server_subprocess",
        lambda *args, **kwargs: captured.append((args, kwargs)),
    )
    events._run_gguf_server_worker(
        app,
        "llamacpp",
        "/ordinary/llama-server",
        "127.0.0.1",
        "8080",
        ("--slots",),
        selection,
        claim,
    )
    args, options = captured[0]
    assert args[2] == [
        "/ordinary/llama-server",
        "--model",
        str(model),
        "--alias",
        "chatbook-llamacpp",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--slots",
    ]
    assert "env" not in options and "private_umask" not in options
    assert claim._snapshot_context is None


def test_snapshot_preflight_refuses_existing_listener_before_directory_or_spawn(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tldw_chatbook.LLM_Management import snapshot_settings
    from tldw_chatbook.LLM_Management.snapshot_settings import SnapshotPreferences

    model = tmp_path / "model.gguf"
    _write_sparse_gguf(model)
    runtime = tmp_path / "llama-server"
    runtime.write_bytes(b"runtime")
    app = _App()
    app.llamacpp_snapshot_service = SimpleNamespace(store=object())
    selection = _selection(GGUFSourceMode.EXTERNAL, external_path=model)
    claim = _reserve(app, "llamacpp", selection)
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: SnapshotPreferences(enabled=True),
    )
    observed = []
    monkeypatch.setattr(
        events,
        "_snapshot_listener_exists",
        lambda url: observed.append(url) or True,
        raising=False,
    )
    spawned = []
    monkeypatch.setattr(
        events, "run_server_subprocess", lambda *args, **kwargs: spawned.append(args)
    )
    events._run_gguf_server_worker(
        app, "llamacpp", str(runtime), "127.0.0.1", "8080", (), selection, claim
    )
    assert observed == ["http://127.0.0.1:8080"]
    assert spawned == []
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None


@pytest.mark.parametrize(
    ("connection_error", "should_launch"),
    [
        pytest.param(TimeoutError("probe timed out"), False, id="timeout"),
        pytest.param(OSError("network unavailable"), False, id="ambiguous-os-error"),
        pytest.param(
            ConnectionRefusedError("no listener"), True, id="connection-refused"
        ),
    ],
)
def test_snapshot_socket_preflight_gates_directory_and_spawn(
    tmp_path, monkeypatch, connection_error, should_launch
):
    from types import SimpleNamespace

    from tldw_chatbook.LLM_Management import snapshot_settings
    from tldw_chatbook.LLM_Management.snapshot_settings import SnapshotPreferences
    from tldw_chatbook.LLM_Management.snapshot_store import SnapshotStore

    model = tmp_path / "model.gguf"
    _write_sparse_gguf(model)
    runtime = tmp_path / "llama-server"
    runtime.write_bytes(b"runtime")
    store = SnapshotStore(tmp_path / "snapshots")
    app = _App()
    app.llamacpp_snapshot_service = SimpleNamespace(store=store)
    selection = _selection(GGUFSourceMode.EXTERNAL, external_path=model)
    claim = _reserve(app, "llamacpp", selection)
    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: SnapshotPreferences(enabled=True),
    )
    observed = []

    def connect(address, *, timeout):
        observed.append((address, timeout))
        raise connection_error

    monkeypatch.setattr(events.socket, "create_connection", connect)
    prepare = store.prepare_launch_directory
    directories = []

    def prepare_directory(launch_id):
        directory = prepare(launch_id)
        directories.append(directory)
        return directory

    monkeypatch.setattr(store, "prepare_launch_directory", prepare_directory)
    spawned = []

    def run(*args, **kwargs):
        spawned.append((args, kwargs))
        assert len(directories) == 1
        assert directories[0].is_dir()
        assert args[2][-3:] == [
            "--slots",
            "--slot-save-path",
            str(directories[0]) + os.sep,
        ]
        return "started"

    monkeypatch.setattr(events, "run_server_subprocess", run)
    result = events._run_gguf_server_worker(
        app, "llamacpp", str(runtime), "127.0.0.1", "8080", (), selection, claim
    )

    assert observed == [(("127.0.0.1", 8080), 5)]
    if should_launch:
        assert result == "started"
        assert len(spawned) == 1
        assert claim._snapshot_context.directory == directories[0]
    else:
        assert result == "llamacpp source preparation failed"
        assert directories == []
        assert spawned == []
        assert claim._snapshot_context is None
        assert server_lifecycle.current_server_claim(app, "llamacpp") is None


_SOURCE_OVERRIDE_ARGUMENTS = (
    ("-m", "/private/other.gguf"),
    ("--model=/private/other.gguf",),
    ("-mu", "https://private.invalid/model.gguf"),
    ("--model-url=https://private.invalid/model.gguf",),
    ("-dr", "private/model:q4"),
    ("--docker-repo=private/model:q4",),
    ("-hf", "private/model"),
    ("-hfr=private/model",),
    ("--hf-repo=private/model",),
    ("-hff", "private.gguf"),
    ("--hf-file=private.gguf",),
    ("--models-dir=/private/models",),
    ("--models-preset", "/private/models.ini"),
    ("--embd-gemma-default",),
    ("--fim-qwen-1.5b-default",),
    ("--fim-qwen-3b-default",),
    ("--fim-qwen-7b-default",),
    ("--fim-qwen-7b-spec",),
    ("--fim-qwen-14b-spec",),
    ("--fim-qwen-30b-default",),
    ("--gpt-oss-20b-default",),
    ("--gpt-oss-120b-default",),
    ("--vision-gemma-4b-default",),
    ("--vision-gemma-12b-default",),
)

_AUXILIARY_MODEL_ARGUMENTS = (
    "--lora",
    "/aux/lora.gguf",
    "--lora-scaled=/aux/scaled.gguf:0.5",
    "--lora-scaled",
    "/aux/scaled-split.gguf:0.25",
    "--lora-init-without-apply",
    "--lora-base",
    "/aux/base.gguf",
    "--control-vector=/aux/control.gguf",
    "--control-vector-scaled",
    "/aux/control-scaled.gguf:0.25",
    "-mm",
    "/aux/mmproj.gguf",
    "--mmproj=/aux/mmproj-equals.gguf",
    "-mmu",
    "https://aux.invalid/mmproj-short.gguf",
    "--mmproj-url=https://aux.invalid/mmproj.gguf",
    "-hfd",
    "aux/draft",
    "-hfrd=aux/draft-alias",
    "--hf-repo-draft=aux/draft-long",
    "--spec-draft-hf",
    "aux/draft-canonical",
    "-md",
    "/aux/draft-short.gguf",
    "--model-draft=/aux/draft.gguf",
    "--spec-draft-model=/aux/draft-canonical.gguf",
    "-mv",
    "/aux/vocoder.gguf",
    "--model-vocoder=/aux/vocoder-long.gguf",
    "-hfv",
    "aux/vocoder-short",
    "-hfrv=aux/vocoder-alias",
    "--hf-repo-v=aux/vocoder",
    "-hffv=vocoder-short.gguf",
    "--hf-file-v",
    "vocoder.gguf",
    "-tk",
    "/aux/talker.gguf",
    "--talker-model=/aux/talker-long.gguf",
    "-c2w",
    "/aux/code2wav-short.gguf",
    "--code2wav-model=/aux/code2wav.gguf",
)


@pytest.mark.parametrize("arguments", _SOURCE_OVERRIDE_ARGUMENTS)
def test_source_override_argument_aliases_and_equals_forms_are_rejected(
    arguments: tuple[str, ...],
) -> None:
    original = tuple(arguments)

    with pytest.raises(ValueError, match="model source"):
        events._validate_gguf_additional_args(arguments)

    assert arguments == original


def test_auxiliary_models_metadata_and_tuning_arguments_remain_accepted() -> None:
    arguments = _AUXILIARY_MODEL_ARGUMENTS + (
        "--threads",
        "4",
        "--alias",
        "friendly-model-name",
        "--tags=model-source-metadata",
        "--models-max",
        "2",
        "--no-models-autoload",
        "--mmproj-offload",
        "--threads-draft",
        "2",
        "--cache-type-k-draft=f16",
        "--spec-default",
        "--hf-token",
        "private-token",
    )

    assert events._validate_gguf_additional_args(arguments) is None
    assert arguments[-1] == "private-token"


@pytest.mark.parametrize(
    ("provider", "mode"),
    (
        ("llamacpp", GGUFSourceMode.MANAGED),
        ("llamacpp", GGUFSourceMode.EXTERNAL),
        ("llamafile", GGUFSourceMode.EMBEDDED),
        ("llamafile", GGUFSourceMode.MANAGED),
        ("llamafile", GGUFSourceMode.EXTERNAL),
    ),
)
@pytest.mark.asyncio
async def test_handlers_preserve_auxiliary_models_alongside_primary_authority(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
    mode: GGUFSourceMode,
) -> None:
    executable = tmp_path / ("llama-server" if provider == "llamacpp" else "llamafile")
    executable.touch()
    external = tmp_path / "external.gguf"
    _write_sparse_gguf(external)
    managed_payload = tmp_path / "managed.gguf"
    selection = _selection(
        mode,
        managed_ref=REF if mode is GGUFSourceMode.MANAGED else None,
        external_path=external if mode is GGUFSourceMode.EXTERNAL else None,
    )
    additional_args = shlex.join(_AUXILIARY_MODEL_ARGUMENTS)
    args_widget = (
        _InputWidget(value=additional_args)
        if provider == "llamacpp"
        else _InputWidget(text=additional_args)
    )
    window = _Window(
        {
            f"#{provider}-exec-path": _InputWidget(value=str(executable)),
            f"#{provider}-host": _InputWidget(value="127.0.0.1"),
            f"#{provider}-port": _InputWidget(value="8123"),
            f"#{provider}-additional-args": args_widget,
            f"#{provider}-log-output": _LogWidget(),
        }
    )
    window.gguf_source_snapshot = lambda _provider: selection  # type: ignore[attr-defined]
    app = _App()
    app.screen_stack = [type("Screen", (), {"llm_window": window})()]
    lease = _Lease()
    commands: list[list[str]] = []

    def capture_command(
        _app: object,
        _provider: str,
        command: list[str],
        *_args: object,
        **_kwargs: object,
    ) -> str:
        commands.append(command)
        return "captured"

    monkeypatch.setattr(events, "managed_service", lambda: object())
    monkeypatch.setattr(
        events,
        "acquire_managed_gguf",
        lambda _service, _reference: (managed_payload, lease),
    )
    monkeypatch.setattr(events, "run_server_subprocess", capture_command)

    handler = (
        events.handle_start_llamacpp_server_button_pressed
        if provider == "llamacpp"
        else events.handle_start_llamafile_server_button_pressed
    )
    await handler(window, app, Button.Pressed(Button("Start")))

    assert len(app.workers) == 1
    work, _worker_options = app.workers[0]
    assert work() == "captured"
    assert len(commands) == 1
    command = commands[0]
    expected = [str(executable)]
    if mode is not GGUFSourceMode.EMBEDDED:
        primary = managed_payload if mode is GGUFSourceMode.MANAGED else external
        primary_flag = "--model" if provider == "llamacpp" else "-m"
        expected.extend((primary_flag, str(primary)))
    if provider == "llamacpp":
        expected.extend(("--alias", "chatbook-llamacpp"))
    expected.extend(("--host", "127.0.0.1", "--port", "8123"))
    expected.extend(_AUXILIARY_MODEL_ARGUMENTS)
    assert command == expected
    assert (
        args_widget.value if provider == "llamacpp" else args_widget.text
    ) == additional_args
    assert all(severity != "error" for _message, severity in app.notifications)
    claim = server_lifecycle.current_server_claim(app, provider)
    assert claim is not None
    assert server_lifecycle.release_server_claim(app, provider, claim)


@pytest.mark.parametrize(
    ("provider", "selection", "additional_args"),
    (
        (
            "llamacpp",
            _selection(GGUFSourceMode.MANAGED, managed_ref=REF),
            "--model /private/override-managed.gguf",
        ),
        (
            "llamacpp",
            _selection(
                GGUFSourceMode.EXTERNAL,
                external_path=Path("/private/original-external.gguf"),
            ),
            "--hf-repo=private/override-external",
        ),
        (
            "llamafile",
            _selection(GGUFSourceMode.EMBEDDED),
            "-m /private/override-embedded.gguf",
        ),
        (
            "llamafile",
            _selection(GGUFSourceMode.MANAGED, managed_ref=REF),
            "--model-url=https://private.invalid/managed.gguf",
        ),
        (
            "llamafile",
            _selection(
                GGUFSourceMode.EXTERNAL,
                external_path=Path("/private/original-llamafile.gguf"),
            ),
            "--hf-file override-external.gguf",
        ),
    ),
)
@pytest.mark.asyncio
async def test_handlers_reject_source_overrides_before_reserving_claim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
    selection: GGUFSourceSelection,
    additional_args: str,
) -> None:
    executable = tmp_path / ("llama-server" if provider == "llamacpp" else "llamafile")
    executable.touch()
    args_widget = (
        _InputWidget(value=additional_args)
        if provider == "llamacpp"
        else _InputWidget(text=additional_args)
    )
    widgets: dict[str, object] = {
        f"#{provider}-exec-path": _InputWidget(value=str(executable)),
        f"#{provider}-host": _InputWidget(value="127.0.0.1"),
        f"#{provider}-port": _InputWidget(value="8001"),
        f"#{provider}-additional-args": args_widget,
        f"#{provider}-log-output": _LogWidget(),
    }
    window = _Window(widgets)
    window.gguf_source_snapshot = lambda _provider: selection  # type: ignore[attr-defined]
    app = _App()
    app.screen_stack = [type("Screen", (), {"llm_window": window})()]
    monkeypatch.setattr(
        events,
        "reserve_server_launch",
        lambda *_args, **_kwargs: pytest.fail(
            "source override reached claim reservation"
        ),
    )
    monkeypatch.setattr(
        events,
        "managed_service",
        lambda: pytest.fail("source override reached managed store"),
    )

    handler = (
        events.handle_start_llamacpp_server_button_pressed
        if provider == "llamacpp"
        else events.handle_start_llamafile_server_button_pressed
    )
    await handler(window, app, Button.Pressed(Button("Start")))

    assert app.workers == []
    assert app._llm_server_launch_claims == {}
    assert app.notifications == [
        (
            ("Invalid tuning or conflicting expert arguments. Use one value per "
             "tuning option; model, alias, host and port belong to the launch controls.")
            if provider == "llamacpp" else
            "Additional arguments cannot select another model source. "
            "Remove the model source option and try again.",
            "error",
        )
    ]
    assert (
        args_widget.value if provider == "llamacpp" else args_widget.text
    ) == additional_args
    captured = repr((app.notifications, app.loguru_logger.records))
    assert "/private/" not in captured
    assert "private.invalid" not in captured


@pytest.mark.parametrize(
    ("provider", "expected_message"),
    [
        ("llamacpp", "Llama.cpp executable was not found."),
        ("llamafile", "Llamafile executable was not found."),
    ],
)
@pytest.mark.asyncio
async def test_missing_executable_is_rejected_before_claim_or_worker(
    tmp_path: Path,
    provider: str,
    expected_message: str,
) -> None:
    missing_executable = tmp_path / "missing-runtime"
    model_id = f"#{provider}-model-path"
    executable = _InputWidget(value=str(missing_executable))
    widgets: dict[str, object] = {
        f"#{provider}-exec-path": executable,
        model_id: _InputWidget(value="" if provider == "llamafile" else "/model.gguf"),
        f"#{provider}-host": _InputWidget(value="127.0.0.1"),
        f"#{provider}-port": _InputWidget(value="8000"),
        f"#{provider}-additional-args": _InputWidget(),
        f"#{provider}-log-output": _LogWidget(),
    }
    window = _Window(widgets)
    app = _App()
    app.screen_stack = [type("Screen", (), {"llm_window": window})()]
    handler = (
        events.handle_start_llamacpp_server_button_pressed
        if provider == "llamacpp"
        else events.handle_start_llamafile_server_button_pressed
    )

    await handler(window, app, Button.Pressed(Button("Start")))

    assert app.notifications == [(expected_message, "error")]
    assert executable.focused is True
    assert app.workers == []
    assert server_lifecycle.current_server_claim(app, provider) is None
    assert window.synced == []


@pytest.mark.asyncio
async def test_retired_vllm_launcher_cannot_spawn_unmanaged_command() -> None:
    widgets: dict[str, object] = {
        "#vllm-python-path": _InputWidget(value="python3"),
        "#vllm-model-path": _InputWidget(value="org/model"),
        "#vllm-host": _InputWidget(value="127.0.0.1"),
        "#vllm-port": _InputWidget(value="8124"),
        "#vllm-additional-args": _InputWidget(text="--dtype float16"),
        "#vllm-log-output": _LogWidget(),
    }
    window = _Window(widgets)
    app = _App()
    app.screen_stack = [type("Screen", (), {"llm_window": window})()]

    await vllm_events.handle_start_vllm_server_button_pressed(
        window,
        app,
        Button.Pressed(Button("Start")),
    )

    assert app.workers == []
    assert server_lifecycle.current_server_claim(app, "vllm") is None
    assert app.notifications == [("Use Check setup before starting vLLM.", "warning")]


@pytest.mark.asyncio
async def test_mlx_command_snapshot_is_unchanged() -> None:
    widgets: dict[str, object] = {
        "#mlx-model-path": _InputWidget(value="org/mlx-model"),
        "#mlx-host": _InputWidget(value="0.0.0.0"),
        "#mlx-port": _InputWidget(value="8125"),
        "#mlx-additional-args": _InputWidget(text="--trust-remote-code"),
        "#mlx-log-output": _LogWidget(),
    }
    window = _Window(widgets)
    app = _App()
    app.screen_stack = [type("Screen", (), {"llm_window": window})()]

    await mlx_events.handle_start_mlx_server_button_pressed(
        window,
        app,
        Button.Pressed(Button("Start")),
    )

    assert len(app.workers) == 1
    work, _options = app.workers[0]
    assert work.args[1] == [
        "python",
        "-m",
        "mlx_lm.server",
        "--model",
        "org/mlx-model",
        "--host",
        "0.0.0.0",
        "--port",
        "8125",
        "--trust-remote-code",
    ]
    claim = server_lifecycle.current_server_claim(app, "mlx")
    assert claim is not None
    server_lifecycle.release_server_claim(app, "mlx", claim)


@pytest.mark.parametrize(
    ("provider", "selection_factory", "model_flag"),
    [
        (
            "llamacpp",
            lambda outside: _selection(
                GGUFSourceMode.MANAGED,
                managed_ref=REF,
                external_path=outside / "PRIVATE_INACTIVE_EXTERNAL.gguf",
            ),
            "--model",
        ),
        (
            "llamacpp",
            lambda outside: _selection(
                GGUFSourceMode.EXTERNAL,
                managed_ref=INACTIVE_REF,
                external_path=outside / "external.gguf",
            ),
            "--model",
        ),
        (
            "llamafile",
            lambda outside: _selection(
                GGUFSourceMode.EMBEDDED,
                managed_ref=INACTIVE_REF,
                external_path=outside / "PRIVATE_INACTIVE_EXTERNAL.gguf",
            ),
            None,
        ),
        (
            "llamafile",
            lambda outside: _selection(
                GGUFSourceMode.MANAGED,
                managed_ref=REF,
                external_path=outside / "PRIVATE_INACTIVE_EXTERNAL.gguf",
            ),
            "-m",
        ),
        (
            "llamafile",
            lambda outside: _selection(
                GGUFSourceMode.EXTERNAL,
                managed_ref=INACTIVE_REF,
                external_path=outside / "external.gguf",
            ),
            "-m",
        ),
    ],
)
def test_source_command_matrix_uses_only_active_authority(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
    selection_factory: Callable[[Path], GGUFSourceSelection],
    model_flag: str | None,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    external = outside / "external.gguf"
    _write_sparse_gguf(external)
    managed_payload = tmp_path / "managed" / "model.gguf"
    lease = _Lease()
    selection = selection_factory(outside)
    app = _App()
    claim = _reserve(app, provider, selection)
    commands: list[list[str]] = []
    acquired: list[ArtifactRef] = []

    def acquire(_service: object, reference: ArtifactRef) -> tuple[Path, _Lease]:
        acquired.append(reference)
        return managed_payload, lease

    def run(
        _app: object,
        actual_provider: str,
        command: list[str],
        actual_claim: object,
        _subprocess_module: object,
        **_kwargs: object,
    ) -> str:
        assert actual_provider == provider
        assert actual_claim is claim
        if selection.mode is GGUFSourceMode.MANAGED:
            assert claim._resource is lease
        commands.append(command)
        return "captured"

    monkeypatch.setattr(events, "managed_service", lambda: object())
    monkeypatch.setattr(events, "acquire_managed_gguf", acquire)
    monkeypatch.setattr(events, "run_server_subprocess", run)

    worker = (
        events.run_llamacpp_server_worker
        if provider == "llamacpp"
        else events.run_llamafile_server_worker
    )
    result = worker(
        app,
        "/private/runtime",
        "127.0.0.1",
        "8123",
        ("--threads", "2"),
        selection,
        claim,
    )

    assert result == "captured"
    assert len(commands) == 1
    command = commands[0]
    expected = ["/private/runtime"]
    if model_flag is None:
        assert "-m" not in command
        assert "--model" not in command
        assert str(external) not in command
        assert str(managed_payload) not in command
    else:
        expected_model = (
            managed_payload if selection.mode is GGUFSourceMode.MANAGED else external
        )
        expected.extend((model_flag, str(expected_model)))
    if provider == "llamacpp":
        expected.extend(("--alias", "chatbook-llamacpp"))
    expected.extend(("--host", "127.0.0.1", "--port", "8123", "--threads", "2"))
    assert command == expected
    assert str(outside / "PRIVATE_INACTIVE_EXTERNAL.gguf") not in command
    assert acquired == ([REF] if selection.mode is GGUFSourceMode.MANAGED else [])
    server_lifecycle.release_server_claim(app, provider, claim)


@pytest.mark.asyncio
async def test_legacy_blank_llamafile_handler_schedules_embedded_static_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executable = tmp_path / "llamafile"
    executable.touch()
    widgets: dict[str, object] = {
        "#llamafile-exec-path": _InputWidget(value=str(executable)),
        "#llamafile-model-path": _InputWidget(value=""),
        "#llamafile-host": _InputWidget(value="127.0.0.1"),
        "#llamafile-port": _InputWidget(value="8000"),
        "#llamafile-additional-args": _InputWidget(text="--threads 2"),
        "#llamafile-log-output": _LogWidget(),
    }
    window = _Window(widgets)
    app = _App()
    app.screen_stack = [type("Screen", (), {"llm_window": window})()]

    await events.handle_start_llamafile_server_button_pressed(
        window,
        app,
        Button.Pressed(Button("Start")),
    )

    assert len(app.workers) == 1
    work, options = app.workers[0]
    assert options["thread"] is True
    assert options["description"] == "Running Llamafile server process"
    assert "/private" not in str(options)
    assert window.synced[0] == "llamafile"
    claim = server_lifecycle.current_server_claim(app, "llamafile")
    assert claim is not None
    assert claim.authority == "Embedded"

    captured: list[list[str]] = []
    monkeypatch.setattr(
        events,
        "run_server_subprocess",
        lambda _app, _provider, command, *_args, **_kwargs: (
            captured.append(command) or "captured"
        ),
    )
    assert await asyncio.to_thread(work) == "captured"
    assert "-m" not in captured[0]
    assert "/private" not in " ".join(widgets["#llamafile-log-output"].lines)
    server_lifecycle.release_server_claim(app, "llamafile", claim)


@pytest.mark.asyncio
async def test_handler_prefers_explicit_source_snapshot_without_model_input(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "llama-server"
    executable.touch()
    widgets: dict[str, object] = {
        "#llamacpp-exec-path": _InputWidget(value=str(executable)),
        "#llamacpp-host": _InputWidget(value="127.0.0.1"),
        "#llamacpp-port": _InputWidget(value="8001"),
        "#llamacpp-additional-args": _InputWidget(value=""),
        "#llamacpp-log-output": _LogWidget(),
    }
    window = _Window(widgets)
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=REF)
    window.gguf_source_snapshot = lambda provider: selection  # type: ignore[attr-defined]
    app = _App()
    app.screen_stack = [type("Screen", (), {"llm_window": window})()]

    await events.handle_start_llamacpp_server_button_pressed(
        window,
        app,
        Button.Pressed(Button("Start")),
    )

    assert len(app.workers) == 1
    claim = server_lifecycle.current_server_claim(app, "llamacpp")
    assert claim is not None
    assert claim.authority == "Managed GGUF"
    server_lifecycle.release_server_claim(app, "llamacpp", claim)


@pytest.mark.asyncio
async def test_external_handler_keeps_event_loop_alive_while_worker_validates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "outside.gguf"
    _write_sparse_gguf(source)
    executable = tmp_path / "llama-server"
    executable.touch()
    widgets: dict[str, object] = {
        "#llamacpp-exec-path": _InputWidget(value=str(executable)),
        "#llamacpp-model-path": _InputWidget(value=str(source)),
        "#llamacpp-host": _InputWidget(value="127.0.0.1"),
        "#llamacpp-port": _InputWidget(value="8001"),
        "#llamacpp-additional-args": _InputWidget(value=""),
        "#llamacpp-log-output": _LogWidget(),
    }
    window = _Window(widgets)
    app = _App()
    app.screen_stack = [type("Screen", (), {"llm_window": window})()]
    entered = threading.Event()
    release = threading.Event()
    worker_threads: list[int] = []
    original_inspect = events.inspect_gguf_structure

    def blocking_inspect(handle: Any, *, file_size: int) -> object:
        worker_threads.append(threading.get_ident())
        entered.set()
        assert release.wait(timeout=5)
        return original_inspect(handle, file_size=file_size)

    monkeypatch.setattr(events, "inspect_gguf_structure", blocking_inspect)
    monkeypatch.setattr(
        events,
        "run_server_subprocess",
        lambda *_args, **_kwargs: "captured",
    )

    await events.handle_start_llamacpp_server_button_pressed(
        window,
        app,
        Button.Pressed(Button("Start")),
    )
    assert len(app.workers) == 1
    work, _options = app.workers[0]
    heartbeat = 0
    pulsing = True

    async def pulse() -> None:
        nonlocal heartbeat
        while pulsing:
            heartbeat += 1
            await asyncio.sleep(0)

    pulse_task = asyncio.create_task(pulse())
    worker_task = asyncio.create_task(asyncio.to_thread(work))
    assert await asyncio.to_thread(entered.wait, 5)
    for _ in range(10):
        await asyncio.sleep(0)

    assert heartbeat > 0
    assert worker_threads and worker_threads[0] != threading.get_ident()
    release.set()
    assert await worker_task == "captured"
    pulsing = False
    await pulse_task
    claim = server_lifecycle.current_server_claim(app, "llamacpp")
    assert claim is not None
    server_lifecycle.release_server_claim(app, "llamacpp", claim)


def test_external_source_validation_is_worker_thread_store_free_and_read_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    managed_root = tmp_path / "managed"
    managed_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    source = outside / "private-external.gguf"
    _write_sparse_gguf(source)
    before_bytes = source.read_bytes()
    before_stat = source.stat()
    before_tree = tuple(
        sorted(
            (path.relative_to(tmp_path), path.stat().st_size)
            for path in tmp_path.rglob("*")
            if path.is_file()
        )
    )
    selection = _selection(GGUFSourceMode.EXTERNAL, external_path=source)
    app = _App()
    claim = _reserve(app, "llamacpp", selection)
    main_thread = threading.get_ident()
    inspection_threads: list[int] = []
    recheck_threads: list[int] = []
    commands: list[list[str]] = []
    source_os_opens: list[Path] = []
    original_inspect = events.inspect_gguf_structure
    original_open_local = events.open_local_gguf
    original_recheck = OpenedLocalGGUF.recheck
    original_os_open = os.open
    original_builtin_open = builtins.open
    original_path_open = Path.open
    meters: list[Any] = []

    class ReadMeter:
        def __init__(self, handle: Any) -> None:
            self.handle = handle
            self.bytes_read = 0
            self.requests: list[int] = []

        def read(self, size: int = -1) -> bytes:
            assert size >= 0, "external validation attempted an unbounded read"
            self.requests.append(size)
            data = self.handle.read(size)
            self.bytes_read += len(data)
            return data

        def __getattr__(self, name: str) -> Any:
            return getattr(self.handle, name)

    @contextmanager
    def metered_open(path: Path):
        with original_open_local(path) as opened:
            meter = ReadMeter(opened.handle)
            meters.append(meter)
            opened.handle = meter
            yield opened

    def fail_managed_service() -> object:
        raise AssertionError("external launch touched managed service")

    def fail_store_operation(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("external launch touched managed artifact state")

    def guarded_os_open(path: object, flags: int, *args: object, **kwargs: object):
        selected = Path(path).absolute()
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            raise AssertionError("external launch attempted a filesystem write")
        if selected == source.absolute():
            source_os_opens.append(selected)
        return original_os_open(path, flags, *args, **kwargs)

    def guarded_builtin_open(
        file: object,
        mode: str = "r",
        *args: object,
        **kwargs: object,
    ) -> Any:
        if any(flag in mode for flag in "wax+"):
            raise AssertionError("external launch attempted a filesystem write")
        if (
            isinstance(file, (str, os.PathLike))
            and Path(file).absolute() == source.absolute()
        ):
            raise AssertionError("external launch reopened the selected source")
        return original_builtin_open(file, mode, *args, **kwargs)

    def guarded_path_open(
        path: Path,
        mode: str = "r",
        *args: object,
        **kwargs: object,
    ) -> Any:
        if any(flag in mode for flag in "wax+"):
            raise AssertionError("external launch attempted a filesystem write")
        if path.absolute() == source.absolute():
            raise AssertionError("external launch reopened the selected source")
        return original_path_open(path, mode, *args, **kwargs)

    def inspect(handle: Any, *, file_size: int) -> object:
        inspection_threads.append(threading.get_ident())
        return original_inspect(handle, file_size=file_size)

    def recheck(opened: OpenedLocalGGUF) -> None:
        recheck_threads.append(threading.get_ident())
        original_recheck(opened)

    monkeypatch.setattr(events, "managed_service", fail_managed_service)
    monkeypatch.setattr(events, "initial_gguf_selection", fail_store_operation)
    monkeypatch.setattr(
        events,
        "ModelArtifactService",
        fail_store_operation,
        raising=False,
    )
    from tldw_chatbook.LLM_Management import llamacpp_comparison_lock

    monkeypatch.setattr(
        llamacpp_comparison_lock, "comparison_host_supported", lambda: False
    )
    monkeypatch.setattr(events, "open_local_gguf", metered_open)
    monkeypatch.setattr(events, "inspect_gguf_structure", inspect)
    monkeypatch.setattr(OpenedLocalGGUF, "recheck", recheck)
    monkeypatch.setattr(os, "open", guarded_os_open)
    monkeypatch.setattr(builtins, "open", guarded_builtin_open)
    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(Path, "write_bytes", fail_store_operation)
    monkeypatch.setattr(Path, "write_text", fail_store_operation)
    for method in (
        "list_installed",
        "acquire",
        "activate",
        "delete",
        "import_local_gguf",
    ):
        monkeypatch.setattr(ModelArtifactService, method, fail_store_operation)
    for operation in ("copy", "copy2", "copyfile"):
        monkeypatch.setattr(shutil, operation, fail_store_operation)
    monkeypatch.setattr(
        events,
        "run_server_subprocess",
        lambda _app, _provider, command, *_args, **_kwargs: (
            commands.append(command) or "captured"
        ),
    )

    results: list[str | None] = []
    thread = threading.Thread(
        target=lambda: results.append(
            events.run_llamacpp_server_worker(
                app,
                "/runtime",
                "127.0.0.1",
                "8001",
                (),
                selection,
                claim,
            )
        )
    )
    thread.start()
    thread.join(timeout=5)

    assert thread.is_alive() is False
    assert results == ["captured"]
    assert inspection_threads and set(inspection_threads) == {thread.ident}
    assert recheck_threads and set(recheck_threads) == {thread.ident}
    assert len(recheck_threads) == 2
    assert main_thread not in inspection_threads
    assert commands[0][commands[0].index("--model") + 1] == str(source.absolute())
    assert source_os_opens == [source.absolute()]
    assert len(meters) == 1
    assert 0 < meters[0].bytes_read <= 4096
    assert max(meters[0].requests) <= 4096
    with original_path_open(source, "rb") as handle:
        assert handle.read() == before_bytes
    after_stat = source.stat()
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
    assert list(managed_root.iterdir()) == []
    assert (
        tuple(
            sorted(
                (path.relative_to(tmp_path), path.stat().st_size)
                for path in tmp_path.rglob("*")
                if path.is_file()
            )
        )
        == before_tree
    )
    server_lifecycle.release_server_claim(app, "llamacpp", claim)


@pytest.mark.parametrize(
    ("case", "expected_recovery"),
    [
        (
            "malformed",
            "The selected file is not a valid GGUF. Choose another file.",
        ),
        (
            "missing",
            "The selected external GGUF is unavailable. Browse for another file.",
        ),
        (
            "symlink",
            "The selected external GGUF is unavailable. Browse for another file.",
        ),
        (
            "special",
            "The selected external GGUF is unavailable. Browse for another file.",
        ),
    ],
)
def test_external_source_rejections_happen_before_popen_without_private_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: str,
    expected_recovery: str,
) -> None:
    private_marker = "PRIVATE_EXTERNAL_SOURCE"
    source = tmp_path / f"{private_marker}.gguf"
    if case == "malformed":
        source.write_bytes(b"not a gguf")
    elif case == "symlink":
        target = tmp_path / "target.gguf"
        _write_sparse_gguf(target)
        try:
            source.symlink_to(target)
        except OSError:
            pytest.skip("symlinks unavailable")
    elif case == "special":
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFO unavailable")
        os.mkfifo(source)

    selection = _selection(GGUFSourceMode.EXTERNAL, external_path=source)
    app = _App()
    claim = _reserve(app, "llamacpp", selection)
    monkeypatch.setattr(
        events,
        "managed_service",
        lambda: pytest.fail("external source touched managed service"),
    )
    monkeypatch.setattr(
        events,
        "run_server_subprocess",
        lambda *_args, **_kwargs: pytest.fail("invalid source reached Popen"),
    )

    result = events.run_llamacpp_server_worker(
        app,
        "/runtime",
        "127.0.0.1",
        "8001",
        (),
        selection,
        claim,
    )

    assert result == "llamacpp source preparation failed"
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    assert app.destination.state_changes == [("llamacpp", expected_recovery)]
    assert selection.external_path == source
    captured = repr(
        (
            result,
            app.destination.state_changes,
            app.notifications,
            app.loguru_logger.records,
        )
    )
    assert private_marker not in captured
    assert "not a gguf" not in captured


def test_external_identity_change_after_inspection_fails_final_recheck_before_popen(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "PRIVATE_SELECTED.gguf"
    _write_sparse_gguf(source)
    original_size = source.stat().st_size
    selection = _selection(GGUFSourceMode.EXTERNAL, external_path=source)
    app = _App()
    claim = _reserve(app, "llamacpp", selection)
    original_inspect = events.inspect_gguf_structure

    def inspect_then_mutate(handle: Any, *, file_size: int) -> object:
        inspected = original_inspect(handle, file_size=file_size)
        # Opening the same file for append remains portable while the admission
        # layer holds its read handle, unlike replacing an open file on Windows.
        with source.open("ab") as stream:
            stream.write(b"\0")
            stream.flush()
            os.fsync(stream.fileno())
        return inspected

    monkeypatch.setattr(events, "inspect_gguf_structure", inspect_then_mutate)
    monkeypatch.setattr(
        events,
        "run_server_subprocess",
        lambda *_args, **_kwargs: pytest.fail("changed source reached Popen"),
    )

    result = events.run_llamacpp_server_worker(
        app,
        "/runtime",
        "127.0.0.1",
        "8001",
        (),
        selection,
        claim,
    )

    assert result == "llamacpp source preparation failed"
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    assert app.destination.state_changes == [
        (
            "llamacpp",
            "The selected external GGUF changed during validation. Retry.",
        )
    ]
    assert source.stat().st_size == original_size + 1
    assert selection.external_path == source
    assert "PRIVATE" not in repr(
        (result, app.destination.state_changes, app.loguru_logger.records)
    )


def test_source_failure_marshalling_fallback_releases_without_worker_ui_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_chatbook.LLM_Management import llamacpp_comparison_lock

    monkeypatch.setattr(
        llamacpp_comparison_lock, "comparison_host_supported", lambda: False
    )
    source = tmp_path / "malformed.gguf"
    source.write_bytes(b"not a gguf")
    selection = _selection(GGUFSourceMode.EXTERNAL, external_path=source)
    app = _App()
    stale = _reserve(app, "llamacpp", selection)

    def reject_marshalling(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("PRIVATE_MARSHALLING_FAILURE")

    app.call_from_thread = reject_marshalling  # type: ignore[method-assign]
    results: list[str | None] = []
    first = threading.Thread(
        target=lambda: results.append(
            events.run_llamacpp_server_worker(
                app,
                "/runtime",
                "127.0.0.1",
                "8001",
                (),
                selection,
                stale,
            )
        )
    )
    first.start()
    first.join(timeout=5)

    assert first.is_alive() is False
    assert results == ["llamacpp source preparation failed"]
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    assert app.destination.state_changes == []

    current = _reserve(app, "llamacpp", selection)
    app.destination.state_changes.append(("llamacpp", "newer status"))
    second = threading.Thread(
        target=lambda: results.append(
            events.run_llamacpp_server_worker(
                app,
                "/runtime",
                "127.0.0.1",
                "8001",
                (),
                selection,
                stale,
            )
        )
    )
    second.start()
    second.join(timeout=5)

    assert second.is_alive() is False
    assert results == [
        "llamacpp source preparation failed",
        "llamacpp source preparation failed",
    ]
    assert server_lifecycle.current_server_claim(app, "llamacpp") is current
    assert app.destination.state_changes == [("llamacpp", "newer status")]
    assert "PRIVATE" not in repr((results, app.destination.state_changes))
    server_lifecycle.release_server_claim(app, "llamacpp", current)


def test_managed_transfer_precedes_popen_and_spawn_failure_closes_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = tmp_path / "managed" / "model.gguf"
    lease = _Lease()
    app = _App()
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=REF)
    claim = _reserve(app, "llamacpp", selection)
    acquired: list[ArtifactRef] = []

    def acquire(_service: object, reference: ArtifactRef) -> tuple[Path, _Lease]:
        acquired.append(reference)
        return payload, lease

    scenario = _Subprocess(
        error=OSError("PRIVATE_SPAWN_FAILURE"),
        before_popen=lambda _command: (
            pytest.fail("lease not transferred before Popen")
            if claim._resource is not lease
            else None
        ),
    )
    monkeypatch.setattr(events, "managed_service", lambda: object())
    monkeypatch.setattr(events, "acquire_managed_gguf", acquire)
    monkeypatch.setattr(events, "subprocess", scenario)

    result = events.run_llamacpp_server_worker(
        app,
        "/runtime",
        "127.0.0.1",
        "8001",
        (),
        selection,
        claim,
    )

    assert acquired == [REF]
    assert scenario.commands[0][2] == str(payload)
    assert result == "llamacpp server failed (category=OSError)"
    assert "PRIVATE" not in result
    assert lease.close_count == 1
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None


def test_rejected_managed_transfer_closes_worker_lease_and_preserves_new_claim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    lease = _Lease()
    app = _App()
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=REF)
    stale = _reserve(app, "llamacpp", selection)
    current = None

    def acquire_after_reservation(_service, _reference):
        nonlocal current
        assert server_lifecycle.release_server_claim(app, "llamacpp", stale)
        current = _reserve(app, "llamacpp", selection)
        return tmp_path / "model.gguf", lease

    monkeypatch.setattr(events, "managed_service", lambda: object())
    monkeypatch.setattr(events, "acquire_managed_gguf", acquire_after_reservation)
    monkeypatch.setattr(
        events,
        "run_server_subprocess",
        lambda *_args, **_kwargs: pytest.fail("stale transfer reached Popen"),
    )

    result = events.run_llamacpp_server_worker(
        app,
        "/runtime",
        "127.0.0.1",
        "8001",
        (),
        selection,
        stale,
    )

    assert result == "llamacpp launch cancelled"
    assert lease.close_count == 1
    assert server_lifecycle.current_server_claim(app, "llamacpp") is current
    assert app.destination.state_changes == []
    server_lifecycle.release_server_claim(app, "llamacpp", current)


@pytest.mark.asyncio
async def test_successful_stop_of_managed_worker_closes_lease_after_process_death(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    lease = _Lease()
    app = _App()
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=REF)
    claim = _reserve(app, "llamacpp", selection)
    process = _BlockingProcess()
    monkeypatch.setattr(events, "managed_service", lambda: object())
    monkeypatch.setattr(
        events,
        "acquire_managed_gguf",
        lambda _service, _reference: (tmp_path / "managed" / "model.gguf", lease),
    )
    monkeypatch.setattr(events, "subprocess", _Subprocess(process))
    results: list[str | None] = []
    worker = threading.Thread(
        target=lambda: results.append(
            events.run_llamacpp_server_worker(
                app,
                "/runtime",
                "127.0.0.1",
                "8001",
                (),
                selection,
                claim,
            )
        )
    )
    worker.start()
    assert await asyncio.to_thread(process.wait_started.wait, 5)

    assert await server_lifecycle.stop_server_process(
        app,
        "llamacpp",
        "Llama.cpp server",
    )
    await asyncio.to_thread(worker.join, 5)

    assert worker.is_alive() is False
    assert results == ["llamacpp server exited (code=0)"]
    assert process.poll() is not None
    assert lease.close_count == 1
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None


def test_cancel_before_managed_preparation_releases_claim_without_acquire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _App()
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=REF)
    claim = _reserve(app, "llamacpp", selection)
    claim.cancel_event.set()
    monkeypatch.setattr(
        events,
        "managed_service",
        lambda: pytest.fail("cancelled launch reached managed service"),
    )

    result = events.run_llamacpp_server_worker(
        app,
        "/runtime",
        "127.0.0.1",
        "8001",
        (),
        selection,
        claim,
    )

    assert result == "llamacpp launch cancelled"
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None


def test_real_managed_lease_blocks_delete_until_exact_claim_and_process_death(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.gguf"
    source.write_bytes(make_gguf(architecture="llama", name="Managed", file_type=7))
    service = ModelArtifactService(
        tmp_path / "store",
        lease_timeout_seconds=0.01,
    )
    reference = service.import_local_gguf(source).reference
    service.activate(reference)
    app = _App()
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=reference)
    claim = _reserve(app, "llamacpp", selection)
    process = _Process(stubborn=True)
    acquired: list[ArtifactRef] = []
    real_acquire = service.acquire

    def acquire_exact(exact_reference: ArtifactRef) -> object:
        acquired.append(exact_reference)
        return real_acquire(exact_reference)

    def cancel_after_publication(
        callback: Any,
        _args: tuple[Any, ...],
        published: Any,
    ) -> None:
        if callback is server_lifecycle.publish_server_process and published:
            claim.cancel_event.set()

    app.after_callback = cancel_after_publication
    monkeypatch.setattr(service, "acquire", acquire_exact)
    monkeypatch.setattr(events, "managed_service", lambda: service)
    monkeypatch.setattr(events, "subprocess", _Subprocess(process))

    result = events.run_llamacpp_server_worker(
        app,
        "/runtime",
        "127.0.0.1",
        "8001",
        (),
        selection,
        claim,
    )

    assert result == "llamacpp launch cancelled"
    assert acquired == [reference]
    assert server_lifecycle.current_server_claim(app, "llamacpp") is claim
    assert server_lifecycle.server_process(app, "llamacpp") is process
    assert claim._resource is not None
    with pytest.raises(ArtifactInUseError):
        service.delete(reference)

    process.running = False
    assert server_lifecycle.clear_server_process(app, "llamacpp", claim, process)
    service.delete(reference)
    assert service.artifact_path(reference).exists() is False


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["manual", "registered", "with-device"])
async def test_real_helper_process_retains_managed_lease_until_exact_reaping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
) -> None:
    source = tmp_path / "source.gguf"
    source.write_bytes(make_gguf(architecture="llama", name="Managed", file_type=7))
    service = ModelArtifactService(
        tmp_path / "store",
        lease_timeout_seconds=0.01,
    )
    reference = service.import_local_gguf(source).reference
    service.activate(reference)
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=reference)
    app = _App()
    claim = _reserve(app, "llamacpp", selection)
    runtime_repo = None
    if mode != "manual":
        if os.name != "posix":
            pytest.skip("Requires POSIX runtime registration")
        from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

        runtime_repo = RuntimeRepository(tmp_path / "runtimes")
        native = tmp_path / "local-server"
        native.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "assert sys.argv[1:] == ['--list-devices']\n"
            "print('Available devices:\\n  CUDA0: Device')\n"
        )
        native.chmod(0o700)
        ref = runtime_repo.register_custom(native, expected_revision=0)
        runtime_repo.select_next(ref, expected_revision=1)
        claim._runtime_ref = ref
    stop_file = tmp_path / "stop-helper"
    helper = (
        "import pathlib,sys,time; "
        "stop=pathlib.Path(sys.argv[1]); deadline=time.monotonic()+10; "
        "\nwhile not stop.exists() and time.monotonic()<deadline: time.sleep(0.01)"
    )
    monkeypatch.setattr(events, "managed_service", lambda: service)
    monkeypatch.setattr(
        events,
        "_build_gguf_server_command",
        lambda *_args: [sys.executable, "-c", helper, str(stop_file)],
    )
    results: list[str | None] = []
    worker = threading.Thread(
        target=lambda: results.append(
            events.run_llamacpp_server_worker(
                app,
                sys.executable,
                "127.0.0.1",
                "8001",
                (),
                selection,
                claim,
                runtime_repository=runtime_repo,
                device="CUDA0" if mode == "with-device" else None,
            )
        )
    )
    process: subprocess.Popen[str] | None = None
    worker.start()
    try:
        deadline = time.monotonic() + 5
        while process is None and time.monotonic() < deadline:
            candidate = server_lifecycle.server_process(app, "llamacpp")
            if candidate is not None:
                process = candidate
                break
            await asyncio.sleep(0.01)

        assert process is not None
        assert isinstance(process, subprocess.Popen)
        assert process.poll() is None
        assert claim._resource is not None
        if runtime_repo is not None:
            runtime_markers = tuple((runtime_repo.root / "claims").glob("*.json"))
            model_markers = tuple((service.locks_path / "local-server-claims").glob("*.json"))
            assert len(runtime_markers) == len(model_markers) == 1
            assert runtime_markers[0].name == model_markers[0].name
        with pytest.raises(ArtifactInUseError):
            service.delete(reference)

        stop_file.touch()
        await asyncio.to_thread(worker.join, 5)

        assert worker.is_alive() is False
        assert results == ["llamacpp server exited (code=0)"]
        assert process.poll() == 0
        assert server_lifecycle.current_server_claim(app, "llamacpp") is None
        if runtime_repo is not None:
            assert not runtime_markers[0].exists()
            assert not model_markers[0].exists()
        service.delete(reference)
        assert service.artifact_path(reference).exists() is False
    finally:
        if process is None:
            process = server_lifecycle.server_process(app, "llamacpp")
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        claim.cancel_event.set()
        await asyncio.to_thread(worker.join, 5)
        if server_lifecycle.current_server_claim(app, "llamacpp") is claim:
            if process is not None and process.poll() is not None:
                server_lifecycle.clear_server_process(
                    app,
                    "llamacpp",
                    claim,
                    process,
                )
            else:
                server_lifecycle.release_server_claim(app, "llamacpp", claim)


@pytest.mark.asyncio
async def test_real_stop_terminates_reaps_and_releases_managed_lease_for_delete(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.gguf"
    source.write_bytes(make_gguf(architecture="llama", name="Managed", file_type=7))
    service = ModelArtifactService(
        tmp_path / "store",
        lease_timeout_seconds=0.01,
    )
    reference = service.import_local_gguf(source).reference
    service.activate(reference)
    app = _App()
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=reference)
    claim = _reserve(app, "llamacpp", selection)
    leased = service.acquire(reference)
    assert server_lifecycle.attach_server_claim_resource(
        app,
        "llamacpp",
        claim,
        leased,
    )
    process = await asyncio.to_thread(
        subprocess.Popen,
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert process.poll() is None
        assert server_lifecycle.publish_server_process(
            app,
            "llamacpp",
            claim,
            process,
        )
        with pytest.raises(ArtifactInUseError):
            service.delete(reference)

        assert await server_lifecycle.stop_server_process(
            app,
            "llamacpp",
            "Llama.cpp server",
        )

        assert process.poll() is not None
        assert process.wait(timeout=0.1) == process.returncode
        assert server_lifecycle.current_server_claim(app, "llamacpp") is None
        assert server_lifecycle.server_process(app, "llamacpp") is None
        assert claim._resource is None
        service.delete(reference)
        assert service.artifact_path(reference).exists() is False
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        if server_lifecycle.current_server_claim(app, "llamacpp") is claim:
            if server_lifecycle.server_process(app, "llamacpp") is process:
                server_lifecycle.clear_server_process(
                    app,
                    "llamacpp",
                    claim,
                    process,
                )
            else:
                server_lifecycle.release_server_claim(app, "llamacpp", claim)


@pytest.mark.asyncio
async def test_real_stop_kills_and_reaps_helper_that_ignores_termination(
    tmp_path: Path,
) -> None:
    if sys.platform == "win32":
        pytest.skip("Python cannot portably ignore TerminateProcess on Windows")
    marker = tmp_path / "ready"
    process = await asyncio.to_thread(
        subprocess.Popen,
        [
            sys.executable,
            "-c",
            (
                "import signal, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "open(sys.argv[1], 'w').close(); "
                "time.sleep(30)"
            ),
            str(marker),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        for _ in range(100):
            if marker.exists():
                break
            await asyncio.sleep(0.01)
        assert marker.exists()

        app = _App()
        selection = _selection(GGUFSourceMode.EXTERNAL, external_path=tmp_path)
        claim = _reserve(app, "llamacpp", selection)
        assert server_lifecycle.publish_server_process(
            app,
            "llamacpp",
            claim,
            process,
        )

        assert await server_lifecycle.stop_server_process(
            app,
            "llamacpp",
            "Llama.cpp server",
        )
        assert process.poll() is not None
        assert process.wait(timeout=0.1) == process.returncode
        assert process.returncode == -signal.SIGKILL
        assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


@pytest.mark.parametrize(
    ("provider", "mode"),
    (
        ("llamacpp", GGUFSourceMode.MANAGED),
        ("llamacpp", GGUFSourceMode.EXTERNAL),
        ("llamafile", GGUFSourceMode.EMBEDDED),
        ("llamafile", GGUFSourceMode.MANAGED),
        ("llamafile", GGUFSourceMode.EXTERNAL),
    ),
)
def test_gguf_nonzero_exit_presents_sanitized_runtime_compatibility_copy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
    mode: GGUFSourceMode,
) -> None:
    external = tmp_path / "PRIVATE-EXTERNAL-SOURCE.gguf"
    _write_sparse_gguf(external)
    managed_payload = tmp_path / "PRIVATE-MANAGED-STORE" / "model.gguf"
    lease = _Lease()
    selection = _selection(
        mode,
        managed_ref=REF if mode is GGUFSourceMode.MANAGED else None,
        external_path=external if mode is GGUFSourceMode.EXTERNAL else None,
    )
    original_selection = selection
    app = _App()
    claim = _reserve(app, provider, selection)
    process = _Process(returncode=37)
    monkeypatch.setattr(events, "managed_service", lambda: object())
    monkeypatch.setattr(
        events,
        "acquire_managed_gguf",
        lambda _service, _reference: (managed_payload, lease),
    )
    monkeypatch.setattr(events, "subprocess", _Subprocess(process))

    worker = (
        events.run_llamacpp_server_worker
        if provider == "llamacpp"
        else events.run_llamafile_server_worker
    )
    result = worker(
        app,
        "/private/runtime",
        "127.0.0.1",
        "8123",
        (),
        selection,
        claim,
    )

    approved = (
        "The runtime could not load this GGUF. Check that its architecture and "
        "quantization are supported."
    )
    assert result == f"{provider} server exited (code=37)"
    assert app.destination.state_changes[-1] == (provider, approved)
    assert selection == original_selection
    assert claim.authority == selection.authority
    assert server_lifecycle.current_server_claim(app, provider) is None
    assert lease.close_count == (1 if mode is GGUFSourceMode.MANAGED else 0)
    presented = repr(app.destination.state_changes)
    assert "code=37" not in presented
    assert "PRIVATE" not in presented
    assert str(external) not in presented
    assert str(managed_payload) not in presented


def test_real_managed_contention_delivers_busy_recovery_without_spawning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "PRIVATE-CONTENDED-SOURCE.gguf"
    source.write_bytes(make_gguf(architecture="llama", name="Busy", file_type=7))
    owner = ModelArtifactService(tmp_path / "PRIVATE-MANAGED-ROOT")
    reference = owner.import_local_gguf(source).reference
    owner.activate(reference)
    contender = ModelArtifactService(
        owner.artifacts_path.parent,
        lease_timeout_seconds=0.01,
    )
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=reference)
    app = _App()
    claim = _reserve(app, "llamacpp", selection)
    monkeypatch.setattr(events, "managed_service", lambda: contender)
    monkeypatch.setattr(
        events,
        "run_server_subprocess",
        lambda *_args, **_kwargs: pytest.fail("busy managed launch reached Popen"),
    )

    with ArtifactOperationLease(
        owner.locks_path,
        reference.lease_key(),
        LeaseMode.EXCLUSIVE,
    ):
        result = events.run_llamacpp_server_worker(
            app,
            "/private/runtime",
            "127.0.0.1",
            "8001",
            (),
            selection,
            claim,
        )

    assert result == "llamacpp source preparation failed"
    assert app.destination.state_changes[-1] == (
        "llamacpp",
        "The managed model store is busy. Try again.",
    )
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    captured = repr(
        (app.destination.state_changes, app.notifications, app.loguru_logger.records)
    )
    assert "PRIVATE" not in captured
    assert str(owner.locks_path) not in captured
    assert selection.managed_ref == reference


def test_managed_source_failure_is_path_private_and_does_not_overwrite_newer_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_marker = "PRIVATE_MANAGED_EXCEPTION"
    app = _App()
    selection = _selection(GGUFSourceMode.MANAGED, managed_ref=REF)
    stale = _reserve(app, "llamacpp", selection)
    current = None

    def fail_after_reservation(_service, _reference):
        nonlocal current
        assert server_lifecycle.release_server_claim(app, "llamacpp", stale)
        current = _reserve(app, "llamacpp", selection)
        raise RuntimeError(private_marker)

    monkeypatch.setattr(events, "managed_service", lambda: object())
    monkeypatch.setattr(events, "acquire_managed_gguf", fail_after_reservation)

    result = events.run_llamacpp_server_worker(
        app,
        "/runtime",
        "127.0.0.1",
        "8001",
        (),
        selection,
        stale,
    )

    assert result == "llamacpp source preparation failed"
    assert server_lifecycle.current_server_claim(app, "llamacpp") is current
    captured = repr((result, app.destination.state_changes, app.loguru_logger.records))
    assert private_marker not in captured
    assert app.destination.state_changes == []
    server_lifecycle.release_server_claim(app, "llamacpp", current)


@pytest.fixture(autouse=True)
def isolate_local_listener_admission(monkeypatch, tmp_path):
    # Source/lease fixtures do not own network listeners. Actual admission has
    # separate loopback tests in test_llamacpp_launch_contract.py.
    monkeypatch.setattr(events, "_preflight_llamacpp_listener", lambda *_args: None)
    # Source fixtures use a per-case config selector that the real profile
    # resolver cannot rebind after collection. Give the active lock its own
    # private root. Its full profile integration is verified by the native gate.
    from tldw_chatbook.LLM_Management import llamacpp_comparison_lock
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    monkeypatch.setattr(
        llamacpp_comparison_lock, "comparison_root", lambda: tmp_path / "launch-lock"
    )
    original_root = RuntimeRepository.root.fget
    assert original_root is not None

    def runtime_root(repository):
        if repository._root is None:
            return tmp_path / "default-runtime-registry"
        return original_root(repository)

    monkeypatch.setattr(RuntimeRepository, "root", property(runtime_root))
    # The real preference loader rides dev's Backup_Recovery-tracked config
    # seam, which is process-state dependent under pytest; the sibling dev
    # tests patch the same source module (enabled=True by default here --
    # tests needing it off patch again per-test).
    from tldw_chatbook.LLM_Management import snapshot_settings
    from tldw_chatbook.LLM_Management.snapshot_settings import SnapshotPreferences

    monkeypatch.setattr(
        snapshot_settings,
        "load_snapshot_preferences",
        lambda: SnapshotPreferences(enabled=True),
    )


@pytest.mark.asyncio
async def test_llamacpp_handler_merges_tuning_and_defaults_port_before_worker(monkeypatch, tmp_path):
    from tldw_chatbook.LLM_Management.llamacpp_profiles import LlamaCppTuning
    executable = tmp_path / 'llama-server'
    executable.touch()
    model = tmp_path / 'model.gguf'
    _write_sparse_gguf(model)
    window = _Window({
        '#llamacpp-exec-path': _InputWidget(value=str(executable)),
        '#llamacpp-host': _InputWidget(value=''),
        '#llamacpp-port': _InputWidget(value=''),
        '#llamacpp-additional-args': _InputWidget(value='--threads 2'),
        '#llamacpp-log-output': _LogWidget(),
    })
    window.gguf_source_snapshot = lambda _provider: _selection(GGUFSourceMode.EXTERNAL, external_path=model)
    window.llamacpp_tuning = lambda: LlamaCppTuning(context_size=4096, gpu_layers=-1)
    app = _App()
    captured = []
    monkeypatch.setattr(events, 'run_server_subprocess', lambda *args, **kwargs: captured.append((args[2], kwargs)))
    await events.handle_start_llamacpp_server_button_pressed(window, app, Button.Pressed(Button('Start')))
    work, _ = app.workers[0]
    work()
    command, options = captured[0]
    assert command[command.index('--port') + 1] == '8080'
    assert command[command.index('--host') + 1] == '127.0.0.1'
    assert command[command.index('--ctx-size') + 1] == '4096'
    assert command[command.index('--n-gpu-layers') + 1] == '-1'
    assert command.count('--threads') == command.count('--alias') == 1
    assert options['diagnostics'] is not None
    claim = server_lifecycle.current_server_claim(app, 'llamacpp')
    assert claim._connection_url == 'http://127.0.0.1:8080'
    assert server_lifecycle.release_server_claim(app, 'llamacpp', claim)


@pytest.fixture
def projector_launch_assets(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    model.write_bytes(make_gguf(architecture="llama"))
    projector = tmp_path / "exact vision projector.gguf"
    projector.write_bytes(
        make_gguf(
            architecture="clip",
            extra_metadata=(MetadataFixture("clip.has_vision_encoder", BOOL, True),),
        )
    )
    # Both artifact locks share one deadline, including filesystem work
    # between acquisitions. Keep contention bounded for deletion checks.
    service = ModelArtifactService(tmp_path / "store", lease_timeout_seconds=0.5)
    monkeypatch.setattr(events, "managed_service", lambda: service)
    return service, model, projector


@pytest.fixture
def test_process_pin_identity(monkeypatch):
    from tldw_chatbook.Utils import local_process_pins

    if os.name != "posix":
        pytest.skip("Exact managed launch pins require POSIX process groups")
    # Keep real process IDs, birth stamps, and file locks. The sandbox blocks
    # macOS's machine identifier query, which the opt-in native gate verifies.
    monkeypatch.setattr(
        local_process_pins, "_machine_boot", lambda: ("a" * 64, "b" * 64)
    )


@pytest.mark.parametrize(
    "model_mode", (GGUFSourceMode.MANAGED, GGUFSourceMode.EXTERNAL)
)
@pytest.mark.parametrize(
    "projector_mode", (ProjectorMode.MANAGED, ProjectorMode.EXTERNAL)
)
def test_typed_projector_launch_uses_one_exact_path_and_complete_claim(
    tmp_path,
    monkeypatch,
    projector_launch_assets,
    test_process_pin_identity,
    model_mode,
    projector_mode,
):
    import json
    from hashlib import sha256

    service, model, external = projector_launch_assets
    model_ref = None
    if model_mode is GGUFSourceMode.MANAGED:
        model_ref = service.import_local_gguf(model).reference
        service.activate(model_ref)
    source = _selection(
        model_mode,
        managed_ref=model_ref,
        external_path=model if model_ref is None else None,
    )
    model_stamp = (
        selected_gguf_identity(source, lambda: service) if model_ref is None else None
    )
    projector_ref = None
    if projector_mode is ProjectorMode.MANAGED:
        projector_ref = service.import_local_projector(external).reference
        projector = ProjectorSelection(projector_mode, managed_ref=projector_ref)
        with service.acquire_llamacpp_artifacts(None, projector_ref) as leased:
            expected = leased.handle.projector_path
    else:
        projector = observe_external_projector(external, service)
        expected = projector.external_path
    assert expected is not None
    expected_refs = sorted(ref for ref in (model_ref, projector_ref) if ref is not None)
    markers = service.locks_path / "local-server-claims"

    def before_popen(command):
        assert command.count("--mmproj") == 1
        assert command[command.index("--mmproj") + 1] == str(expected.resolve())
        assert command[command.index("--model") + 1] == str(
            (service.artifact_path(model_ref) / "model.gguf").resolve()
            if model_ref is not None
            else model
        )
        assert (
            claim._projector_identity.sha256
            == sha256(external.read_bytes()).hexdigest()
        )
        pins = tuple(markers.glob("*.json"))
        assert bool(pins) == bool(expected_refs)
        if pins:
            assert len(pins) == 1
            raw = pins[0].read_text()
            assert str(tmp_path) not in raw
            assert json.loads(raw)["references"] == [
                ref.to_dict() for ref in expected_refs
            ]
            assert json.loads(raw)["process"]["child_pid"] is None
        for ref in expected_refs:
            with pytest.raises(ArtifactInUseError):
                service.delete(ref)

    # A spawn refusal exercises real pin/lease cleanup without inventing a PID.
    spawn = _Subprocess(error=OSError("private"), before_popen=before_popen)
    monkeypatch.setattr(events, "subprocess", spawn)
    app = _App()
    claim = _reserve(app, "llamacpp", source)
    result = events.run_llamacpp_server_worker(
        app,
        "/runtime",
        "127.0.0.1",
        "8001",
        (),
        source,
        claim,
        environment={},
        projector=projector,
        projector_model_stamp=model_stamp,
    )
    assert result == "llamacpp server failed (category=OSError)"
    assert len(spawn.commands) == 1
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    assert not tuple(markers.glob("*.json"))
    for ref in expected_refs:
        service.delete(ref)


@pytest.mark.parametrize(
    "changed", ("model", "projector", "projector-during-preflight", "managed-path")
)
def test_typed_projector_refuses_replaced_files_and_managed_path_before_spawn(
    tmp_path, monkeypatch, projector_launch_assets, changed
):
    service, model, external = projector_launch_assets
    source = _selection(GGUFSourceMode.EXTERNAL, external_path=model)
    model_stamp = selected_gguf_identity(source, lambda: service)
    projector = observe_external_projector(external, service)

    def replace_same_bytes(path):
        replacement = tmp_path / "replacement.gguf"
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)

    if changed == "model":
        replace_same_bytes(model)
    elif changed == "projector":
        replace_same_bytes(external)
    elif changed == "projector-during-preflight":
        monkeypatch.setattr(
            events,
            "_preflight_llamacpp_listener",
            lambda *_: replace_same_bytes(external),
        )
    else:
        ref = service.import_local_projector(external).reference
        with service.acquire_llamacpp_artifacts(None, ref) as handle:
            selected_path = handle.handle.projector_path
            with events.open_local_gguf(selected_path) as opened:
                projector = ProjectorSelection(
                    ProjectorMode.EXTERNAL,
                    external_path=opened.path,
                    external_stamp=opened.identity,
                )

    app = _App()
    unavailable = []
    app.destination.llamacpp_projector_unavailable = lambda *args: unavailable.append(
        args
    )
    claim = _reserve(app, "llamacpp", source)
    spawn = _Subprocess()
    monkeypatch.setattr(events, "subprocess", spawn)
    result = events.run_llamacpp_server_worker(
        app,
        "/runtime",
        "127.0.0.1",
        "8001",
        (),
        source,
        claim,
        environment={},
        projector=projector,
        projector_model_stamp=model_stamp,
    )
    assert "failed" in result
    assert not spawn.commands
    assert unavailable == [(source, projector, model_stamp)]
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    assert str(tmp_path) not in repr(app.destination.state_changes)


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", [False, True])
async def test_real_process_owns_both_managed_artifacts_until_reaped(
    tmp_path,
    monkeypatch,
    projector_launch_assets,
    test_process_pin_identity,
    registered,
):
    import json

    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    service, model, external = projector_launch_assets
    model_ref = service.import_local_gguf(model).reference
    projector_ref = service.import_local_projector(external).reference
    service.activate(model_ref)
    source = _selection(GGUFSourceMode.MANAGED, managed_ref=model_ref)
    projector = ProjectorSelection(ProjectorMode.MANAGED, managed_ref=projector_ref)
    helper = tmp_path / "fixture-server"
    helper.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(20)\n")
    helper.chmod(0o700)
    runtimes = RuntimeRepository(tmp_path / "runtimes")
    app = _App()
    claim = _reserve(app, "llamacpp", source)
    if registered:
        runtime = runtimes.register_custom(helper, expected_revision=0)
        runtimes.select_next(runtime, expected_revision=1)
        claim._runtime_ref = runtime

    worker = asyncio.create_task(
        asyncio.to_thread(
            events.run_llamacpp_server_worker,
            app,
            str(helper),
            "127.0.0.1",
            "8001",
            (),
            source,
            claim,
            environment={},
            runtime_repository=runtimes,
            projector=projector,
        )
    )
    process = None
    try:
        async with asyncio.timeout(8):
            while process is None and not worker.done():
                process = server_lifecycle.server_process(app, "llamacpp")
                await asyncio.sleep(0.02)
        assert process is not None, worker.result() if worker.done() else None
        assert process.poll() is None
        (marker,) = (service.locks_path / "local-server-claims").glob("*.json")
        data = json.loads(marker.read_bytes())
        assert data["process"]["child_pid"] == process.pid
        assert data["process"]["child_birth"] is not None
        assert data["references"] == [
            ref.to_dict() for ref in sorted((model_ref, projector_ref))
        ]
        if registered:
            runtime_marker = runtimes.root / "claims" / marker.name
            assert runtime_marker.is_file()
            assert json.loads(runtime_marker.read_bytes())["artifacts"] == [
                list(ref.values()) for ref in data["references"]
            ]
        for ref in (model_ref, projector_ref):
            with pytest.raises(ArtifactInUseError):
                service.delete(ref)
        stale = server_lifecycle.ServerLaunchClaim("llamacpp")
        assert not server_lifecycle.clear_server_process(
            app, "llamacpp", stale, process
        )
        assert process.poll() is None and marker.is_file()
        assert await server_lifecycle.stop_server_process(app, "llamacpp", "Llama.cpp")
        await asyncio.wait_for(worker, timeout=8)
        assert process.poll() is not None
        assert not marker.exists()
        assert server_lifecycle.current_server_claim(app, "llamacpp") is None
        for ref in (model_ref, projector_ref):
            service.delete(ref)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
        claim.cancel_event.set()
        await asyncio.wait_for(worker, timeout=8)


@pytest.mark.parametrize("outcome", ("cancelled", "stale", "managed-stamp"))
def test_typed_projector_preparation_fences_cancel_stale_and_replaced_managed_file(
    projector_launch_assets, test_process_pin_identity, monkeypatch, outcome
):
    from tldw_chatbook.Model_Artifacts.local_server_pins import LocalServerArtifactPin

    service, model, external = projector_launch_assets
    model_ref = service.import_local_gguf(model).reference
    service.activate(model_ref)
    projector_ref = service.import_local_projector(external).reference
    with service.acquire_llamacpp_artifacts(None, projector_ref) as files:
        path = files.handle.projector_path
        assert path is not None
        with events.open_local_gguf(path) as opened:
            managed_stamp = opened.identity
    projector = ProjectorSelection(
        ProjectorMode.MANAGED,
        managed_ref=projector_ref,
        managed_stamp=managed_stamp,
    )
    source = _selection(GGUFSourceMode.MANAGED, managed_ref=model_ref)
    app = _App()
    claim = _reserve(app, "llamacpp", source)
    successor = None
    if outcome == "managed-stamp":
        replacement = path.with_name("replacement.gguf")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
    else:
        pin = service.pin_local_server_artifacts

        def interrupt(leased, marker):
            nonlocal successor
            result = pin(leased, marker)
            assert isinstance(result, LocalServerArtifactPin)
            if outcome == "stale":
                assert server_lifecycle.release_server_claim(app, "llamacpp", claim)
                successor = _reserve(app, "llamacpp", source)
            else:
                claim.cancel_event.set()
            return result

        monkeypatch.setattr(service, "pin_local_server_artifacts", interrupt)

    spawn = _Subprocess()
    monkeypatch.setattr(events, "subprocess", spawn)
    result = events.run_llamacpp_server_worker(
        app,
        "/runtime",
        "127.0.0.1",
        "8001",
        (),
        source,
        claim,
        environment={},
        projector=projector,
    )
    assert not spawn.commands
    assert result.endswith(
        "source preparation failed"
        if outcome == "managed-stamp"
        else "launch cancelled"
    )
    assert server_lifecycle.current_server_claim(app, "llamacpp") is successor
    assert not tuple((service.locks_path / "local-server-claims").glob("*.json"))
    for ref in (model_ref, projector_ref):
        service.delete(ref)


def test_registered_typed_projector_refuses_an_oversized_process_closure(
    tmp_path, projector_launch_assets, test_process_pin_identity, monkeypatch
):
    from Tests.Model_Artifacts.test_service import artifact_file, descriptor
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository
    from tldw_chatbook.Model_Artifacts import ArtifactFormat, ArtifactRole

    service, model, external = projector_launch_assets
    # This case needs 33 independently admitted leases before the runtime
    # checks its pin size. The fixture's short contention budget is for one
    # or two files and can expire before this assertion reaches the pin.
    service = ModelArtifactService(
        service.artifacts_path.parent, lease_timeout_seconds=5
    )
    monkeypatch.setattr(events, "managed_service", lambda: service)
    projector_ref = service.import_local_projector(external).reference
    bundle = tmp_path / "declared"
    bundle.mkdir()
    (bundle / "model.gguf").write_bytes(model.read_bytes())
    references = tuple(
        ArtifactRef(f"dependency-{i}", "verified", "file") for i in range(31)
    )
    for ref in references:
        service.install(
            descriptor(
                reference=ref,
                role=ArtifactRole.DEPENDENCY,
                format=ArtifactFormat.GGUF,
                precision=ref.variant,
                files=(artifact_file(model.read_bytes(), "model.gguf"),),
            ),
            bundle,
        )
    model_ref = ArtifactRef("model-with-dependencies", "verified", "file")
    service.install(
        descriptor(
            reference=model_ref,
            format=ArtifactFormat.GGUF,
            precision=model_ref.variant,
            files=(artifact_file(model.read_bytes(), "model.gguf"),),
            dependencies=references,
        ),
        bundle,
    )
    service.activate(model_ref)
    helper = tmp_path / "runtime"
    helper.write_text("#!/bin/sh\nexit 0\n")
    helper.chmod(0o700)
    runtimes = RuntimeRepository(tmp_path / "runtimes")
    runtime = runtimes.register_custom(helper, expected_revision=0)
    runtimes.select_next(runtime, expected_revision=1)
    app = _App()
    source = _selection(GGUFSourceMode.MANAGED, managed_ref=model_ref)
    claim = _reserve(app, "llamacpp", source)
    claim._runtime_ref = runtime
    spawn = _Subprocess()
    monkeypatch.setattr(events, "subprocess", spawn)

    result = events.run_llamacpp_server_worker(
        app,
        str(helper),
        "127.0.0.1",
        "8001",
        (),
        source,
        claim,
        environment={},
        runtime_repository=runtimes,
        projector=ProjectorSelection(ProjectorMode.MANAGED, managed_ref=projector_ref),
    )

    assert result == "llamacpp server failed (category=RuntimeRegistryError)"
    assert not spawn.commands
    assert server_lifecycle.current_server_claim(app, "llamacpp") is None
    assert "claim information exceeds" in app.destination.state_changes[-1][1]
    assert not tuple((service.locks_path / "local-server-claims").glob("*.json"))
    assert not tuple((runtimes.root / "claims").glob("*.json"))
    for ref in (projector_ref, model_ref, *references):
        service.delete(ref)
