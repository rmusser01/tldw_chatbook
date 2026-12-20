"""Exercise runtime rollback with the real launcher and an owned fixture server."""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from Tests.LLM_Management.test_llamacpp_runtime_bundle import make_bundle_archive
from Tests.Model_Artifacts.gguf_test_helpers import make_gguf
from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
    llm_management_events as events,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
    server_lifecycle as lifecycle,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    GGUFSourceMode,
    GGUFSourceSelection,
)
from tldw_chatbook.LLM_Management import (
    llamacpp_runtime_bundle,
    llamacpp_runtime_install,
)
from tldw_chatbook.LLM_Management.llamacpp_connection import (
    LlamaCppConnectionOwner,
    LlamaCppProbeResult,
    local_launch_target,
    probe_llamacpp_target,
)
from tldw_chatbook.LLM_Management.llamacpp_diagnostics import DiagnosticSink
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeRef,
    RuntimeRegistryError,
    RuntimeRepository,
)
from tldw_chatbook.LLM_Management.snapshot_service import LlamaCppSnapshotService
from tldw_chatbook.LLM_Management.snapshot_store import SnapshotStore
from tldw_chatbook.Model_Artifacts import ArtifactInUseError, ModelArtifactService
from tldw_chatbook.UI.Navigation.llamacpp_handoff import (
    LlamaCppConsoleIntent,
    owner_has_current_intent,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.loopback_network,
    pytest.mark.skipif(os.name != "posix", reason="Requires POSIX runtime claims"),
]

_LAUNCH_ARGS = (
    "--ctx-size",
    "512",
    "--parallel",
    "1",
    "--gpu-layers",
    "0",
    "--threads",
    "2",
    "--flash-attn",
    "off",
    "--batch-size",
    "64",
    "--ubatch-size",
    "64",
    "--fit",
    "off",
    "--device",
    "none",
    "--no-mmproj",
)

_FIXTURE_SCRIPT = """
import http.server
import json
import sys
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

if OUTCOME == "failed-start":
    print("failed to load model", file=sys.stderr, flush=True)
    sys.exit(21)

def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]

MODEL = arg("--model")
ALIAS = arg("--alias")
for line in (
    "sched_reserve:        CPU compute buffer size =     1.00 MiB",
    "load_tensors: offloaded 0/2 layers to GPU",
    "llama_context: n_ctx                 = 512",
    "llama_context: n_ctx_seq             = 512",
    "llama_context: n_batch               = 64",
    "llama_context: n_ubatch              = 64",
    "llama_context: flash_attn            = disabled",
    "llama_kv_cache: size = 1.00 MiB (  512 cells,  1 layers,  1/1 seqs), K (f16): 0.50 MiB, V (f16): 0.50 MiB",
    "system_info: n_threads = 2 (n_threads_batch = 2) / 8 | CPU : NEON = 1 |",
):
    print(line, file=sys.stderr, flush=True)

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_json(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        responses = {
            "/health": {"status": "ok"},
            "/v1/models": {"object": "list", "data": [{"id": ALIAS, "object": "model"}]},
            "/props": {
                "model_alias": ALIAS,
                "model_path": MODEL,
                "build_info": BUILD,
                "total_slots": 1,
                "default_generation_settings": {"n_ctx": 512},
                "modalities": {"vision": False, "video": False, "audio": False},
            },
            "/slots": [{"id": 0, "n_ctx": 512, "is_processing": False}],
        }
        if self.path in responses:
            self.send_json(200, responses[self.path])
        else:
            self.send_json(404, {})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/chat/completions":
            if (
                payload.get("model") != ALIAS
                or payload.get("stream") is not False
                or payload.get("max_tokens") != 8
                or not payload.get("messages")
            ):
                self.send_json(400, {})
                return
            self.send_json(200, {
                "id": "chatcmpl-fixture",
                "object": "chat.completion",
                "created": 1,
                "model": ALIAS,
                "system_fingerprint": BUILD,
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "" if OUTCOME == "failed-inference" else "hello",
                    },
                }],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            })
            return
        url = urlsplit(self.path)
        if url.path == "/slots/0" and parse_qs(url.query) == {"action": ["save"]}:
            filename = payload["filename"]
            state = b"fixture prompt cache"
            (Path(arg("--slot-save-path")) / filename).write_bytes(state)
            self.send_json(200, {
                "id_slot": 0, "filename": filename, "n_saved": 3, "n_written": len(state),
            })
        else:
            self.send_json(404, {})

    def log_message(self, *args):
        pass

with http.server.ThreadingHTTPServer((arg("--host"), int(arg("--port"))), Handler) as server:
    watchdog = threading.Timer(45, server.shutdown)
    watchdog.daemon = True
    watchdog.start()
    server.serve_forever()
"""


def _script(build: str, outcome: str) -> bytes:
    return (
        f"#!{sys.executable}\nBUILD = {build!r}\nOUTCOME = {outcome!r}\n"
        + _FIXTURE_SCRIPT
    ).encode()


def _register_a(repo: RuntimeRepository, root: Path) -> RuntimeRef:
    executable = root / "server-a"
    executable.write_bytes(_script("b12344-abcdef123", "qualified"))
    executable.chmod(0o700)
    return repo.register_custom(executable, expected_revision=0)


def _install_b(
    repo: RuntimeRepository, root: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> RuntimeRef:
    from Tests.LLM_Management import test_llamacpp_runtime_bundle as fixture

    with monkeypatch.context() as archive_fixture:
        archive_fixture.setitem(
            fixture._FILES, "llama-server", _script("b12345-111111111", outcome)
        )
        pin, archive = make_bundle_archive(root)
    monkeypatch.setattr(
        llamacpp_runtime_bundle.ReleasePin, "host_supported", lambda _: True
    )

    async def staged_fixture(_pin, destination, cancel, on_bytes):
        assert not cancel.is_set()
        shutil.copyfile(archive, destination)
        on_bytes(pin.archive_size)

    monkeypatch.setattr(
        llamacpp_runtime_install, "download_pinned_release", staged_fixture
    )
    return llamacpp_runtime_install.RuntimeInstaller(repo, pins=(pin,)).install_release(
        pin.pin_id, threading.Event(), lambda *_: None
    )


def _app():
    loop = asyncio.get_running_loop()
    statuses = []
    app = SimpleNamespace(
        _llm_server_lifecycle_lock=threading.RLock(),
        _llm_server_launch_claims={},
        llamacpp_server_process=None,
        screen_stack=[
            SimpleNamespace(
                llm_window=SimpleNamespace(
                    is_mounted=True,
                    _handle_server_process_state_change=lambda provider, status: (
                        statuses.append(status)
                    ),
                )
            )
        ],
        fixture_statuses=statuses,
        notify=lambda *args, **kwargs: None,
    )

    async def invoke(callback, args):
        return callback(*args)

    app.call_from_thread = lambda callback, *args: asyncio.run_coroutine_threadsafe(
        invoke(callback, args), loop
    ).result(timeout=10)
    return app


@asynccontextmanager
async def _start(app, repo, ref, selection):
    # Fresh ephemeral ports avoid a prior fixture connection's TIME_WAIT.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = str(listener.getsockname()[1])
    claim = lifecycle.reserve_server_launch(app, "llamacpp", selection.authority)
    assert claim is not None
    claim._runtime_ref = ref
    claim._diagnostics = DiagnosticSink()
    claim._connection_url = local_launch_target("127.0.0.1", port, _LAUNCH_ARGS, {})
    worker = asyncio.create_task(
        asyncio.to_thread(
            events.run_llamacpp_server_worker,
            app,
            "",
            "127.0.0.1",
            port,
            _LAUNCH_ARGS,
            selection,
            claim,
            {},
            runtime_repository=repo,
        )
    )
    try:
        yield claim, worker
    finally:
        if lifecycle.claim_is_current(app, "llamacpp", claim):
            await lifecycle.stop_server_process(
                app, "llamacpp", "fixture", expected_claim=claim
            )
        await asyncio.wait_for(worker, 15)
        assert lifecycle.current_server_claim(app, "llamacpp") is None


async def _ready(app, claim, worker, owner):
    request = owner.begin(
        claim._connection_url,
        runtime_owner="lab_process",
        live_check=lambda: lifecycle.snapshot_claim_is_live(app, claim),
    )
    async with asyncio.timeout(8):
        # The startup diagnostics and HTTP readiness are observed by separate
        # workers. Initiate the explicit test after both have reached the UI.
        while True:
            if worker.done():
                pytest.fail(
                    f"Fixture stopped before readiness: {worker.result()} ({app.fixture_statuses})"
                )
            if owner.snapshot().target is None:
                owner.accept(await probe_llamacpp_target(request, timeout_seconds=1))
            elif claim._diagnostics.cpu_qualification_settings() is not None:
                break
            await asyncio.sleep(0.05)
    target = owner.snapshot().target
    assert target.model_id == "chatbook-llamacpp"
    return target


async def _wait_snapshots(snapshots, predicate):
    changed = asyncio.Event()
    unsubscribe = snapshots.subscribe(changed.set)
    try:
        async with asyncio.timeout(8):
            while True:
                view = snapshots.view()
                if predicate(view):
                    return view
                await changed.wait()
                changed.clear()
    finally:
        unsubscribe()


@pytest.mark.parametrize("outcome", ["failed-start", "failed-inference", "qualified"])
async def test_rollback_selects_only_the_next_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
):
    source = tmp_path / "source.gguf"
    source.write_bytes(make_gguf(architecture="llama", name="Qualification fixture"))
    models = ModelArtifactService(tmp_path / "models", lease_timeout_seconds=0.01)
    model_ref = models.import_local_gguf(source).reference
    models.activate(model_ref)
    monkeypatch.setattr(events, "managed_service", lambda: models)
    selection = GGUFSourceSelection(mode=GGUFSourceMode.MANAGED, managed_ref=model_ref)
    repo = RuntimeRepository(tmp_path / "runtimes")
    a = _register_a(repo, tmp_path)
    repo.select_next(a, expected_revision=repo.load().revision)

    app = _app()
    owner = LlamaCppConnectionOwner()
    snapshots = None
    if outcome == "qualified":
        from tldw_chatbook.LLM_Management import snapshot_service, snapshot_settings

        preferences = snapshot_settings.SnapshotPreferences(enabled=True)
        monkeypatch.setattr(
            snapshot_settings, "load_snapshot_preferences", lambda: preferences
        )
        monkeypatch.setattr(
            snapshot_service, "load_snapshot_preferences", lambda: preferences
        )
        snapshots = app.llamacpp_snapshot_service = LlamaCppSnapshotService(
            SnapshotStore(tmp_path / "snapshots"),
            lambda claim: lifecycle.snapshot_claim_is_live(app, claim),
        )

    try:
        async with _start(app, repo, a, selection) as (claim, worker):
            target = await _ready(app, claim, worker, owner)
            if snapshots is not None:
                await _wait_snapshots(snapshots, lambda view: bool(view.slots))
                snapshots.start_save(0)
                saved = await _wait_snapshots(
                    snapshots, lambda view: view.operation_id is None
                )
                (record,) = saved.catalog.records
                assert record.compatibility.runtime_generation == a
            from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_runtime_qualification import (
                QualificationSubmission,
                qualify_running_runtime,
            )

            qualified_a = await qualify_running_runtime(
                app, claim, owner, target, repo, expected_revision=repo.load().revision
            )
            history = qualified_a.history[0]
            (receipt_a,) = history.receipts
            assert receipt_a.ref == a
            a_intent = LlamaCppConsoleIntent.from_target(target)
            assert owner_has_current_intent(owner, a_intent)

        assert not owner_has_current_intent(owner, a_intent)
        b = await asyncio.to_thread(_install_b, repo, tmp_path, monkeypatch, outcome)
        installed = repo.load()
        assert installed.selected == a and installed.history == qualified_a.history
        repo.select_next(b, expected_revision=installed.revision)
        async with _start(app, repo, b, selection) as (claim, worker):
            if outcome == "failed-start":
                assert (
                    await asyncio.wait_for(worker, 8)
                    == "llamacpp server exited (code=21)"
                )
                assert owner.snapshot().target is None
            else:
                target = await _ready(app, claim, worker, owner)
                b_intent = LlamaCppConsoleIntent.from_target(target)
                if outcome == "failed-inference":
                    submission = QualificationSubmission()
                    with pytest.raises(
                        RuntimeRegistryError, match="usable qualification completion"
                    ):
                        await qualify_running_runtime(
                            app,
                            claim,
                            owner,
                            target,
                            repo,
                            expected_revision=repo.load().revision,
                            submission=submission,
                        )
                    assert not submission.is_cancelled()
                else:
                    qualified_b = await qualify_running_runtime(
                        app,
                        claim,
                        owner,
                        target,
                        repo,
                        expected_revision=repo.load().revision,
                    )
                    assert [entry.ref for entry in qualified_b.history[0].receipts] == [
                        b,
                        a,
                    ]
                    assert qualified_b.history[0].context == history.context
            before_rollback = repo.load()
            assert before_rollback.selected == b
            if outcome != "qualified":
                assert before_rollback.history == qualified_a.history
            rollback = repo.rollback(
                history.context, expected_revision=before_rollback.revision
            )
            assert rollback.selected == a
            assert rollback.history == before_rollback.history
            if outcome != "failed-start":
                assert owner_has_current_intent(owner, b_intent)
                assert lifecycle.snapshot_claim_is_live(app, claim)
                assert claim._runtime_ref == b
                async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
                    props = await client.get(f"{target.base_url}/props")
                assert props.status_code == 200
                assert props.json()["build_info"] == "b12345-111111111"
                assert not await lifecycle.stop_server_process(
                    app,
                    "llamacpp",
                    "stale stop",
                    expected_claim=lifecycle.ServerLaunchClaim("llamacpp"),
                )
                with pytest.raises(ArtifactInUseError):
                    models.delete(model_ref)
                with pytest.raises(RuntimeRegistryError, match="still in use"):
                    repo.remove_owned(b, expected_revision=rollback.revision)
            if snapshots is not None:
                await _wait_snapshots(
                    snapshots,
                    lambda view: (
                        dict(view.snapshot_compatibility).get(record.snapshot_id)
                        == "different"
                    ),
                )
                snapshots.start_restore(record.snapshot_id, 0)
                refused = await _wait_snapshots(
                    snapshots, lambda view: view.operation_id is None
                )
                assert refused.message == "compatibility_mismatch"
                assert refused.catalog.records == (record,)

        assert not list((repo.root / "claims").glob("*.json"))
        assert not list((models.locks_path / "local-server-claims").glob("*.json"))
        assert owner.snapshot().target is None
        if outcome == "qualified":
            with pytest.raises(RuntimeRegistryError, match="retained for rollback"):
                repo.remove_owned(b, expected_revision=rollback.revision)
        else:
            removed = repo.remove_owned(b, expected_revision=rollback.revision)
            assert [row.ref for row in removed.records] == [a]
            assert removed.history == rollback.history
            assert not (repo.root / "installs" / b.runtime_id).exists()
        async with _start(app, repo, a, selection) as (claim, worker):
            target = await _ready(app, claim, worker, owner)
            assert not owner_has_current_intent(owner, a_intent)
            if outcome != "failed-start":
                assert not owner_has_current_intent(owner, b_intent)
            fresh_intent = LlamaCppConsoleIntent.from_target(target)
            assert owner_has_current_intent(owner, fresh_intent)
            requalified = await qualify_running_runtime(
                app, claim, owner, target, repo, expected_revision=repo.load().revision
            )
            latest = requalified.history[0].receipts[0]
            assert latest.ref == a
            assert latest.claim_id != receipt_a.claim_id
            if snapshots is not None:
                await _wait_snapshots(
                    snapshots,
                    lambda view: (
                        dict(view.snapshot_compatibility).get(record.snapshot_id)
                        == "matching"
                    ),
                )
                assert snapshots.view().catalog.records == (record,)
        assert not owner_has_current_intent(owner, fresh_intent)
        models.delete(model_ref)
    finally:
        if snapshots is not None:
            await snapshots.shutdown()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_qualification_rejects_another_process_serving_the_verified_endpoint(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
        llamacpp_runtime_qualification as qualification,
    )

    # Start and register an ordinary fixture child, then pair its live claim
    # with another listener on the same loopback address and a different port.
    # A ready target and an exact child are insufficient unless they own the
    # same socket.
    app = _app()
    path = tmp_path / "registered.gguf"
    path.write_bytes(make_gguf(architecture="llama"))
    selected = GGUFSourceSelection(mode=GGUFSourceMode.EXTERNAL, external_path=path)
    repo = RuntimeRepository(tmp_path / "runtimes")
    ensure_a = _register_a(repo, tmp_path)
    repo.select_next(ensure_a, expected_revision=repo.load().revision)
    owner = LlamaCppConnectionOwner()

    async def wrong_listener_would_be_contacted(*_args, **_kwargs):
        pytest.fail("Another process received a qualification request")

    monkeypatch.setattr(
        qualification, "check_runtime_inference", wrong_listener_would_be_contacted
    )
    async with _start(app, repo, ensure_a, selected) as (claim, worker):
        await _ready(app, claim, worker, owner)
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            claim._connection_url = f"http://127.0.0.1:{other.getsockname()[1]}"
            request = owner.begin(
                claim._connection_url,
                runtime_owner="lab_process",
                live_check=lambda: lifecycle.snapshot_claim_is_live(app, claim),
            )
            owner.accept(
                LlamaCppProbeResult(
                    request, "ready", (request.model_id,), request.model_id
                )
            )
            with pytest.raises(RuntimeRegistryError, match="listener"):
                await qualification.qualify_running_runtime(
                    app,
                    claim,
                    owner,
                    owner.snapshot().target,
                    repo,
                    expected_revision=repo.load().revision,
                )
    assert repo.load().history == ()
