"""Exact private-profile/process admission for visible A/B comparisons."""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.Model_Artifacts.gguf_test_helpers import make_gguf
from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
    llm_management_events as events,
    server_lifecycle as lifecycle,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    initial_gguf_selection,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events import llamacpp_comparison_owner as owners
from tldw_chatbook.LLM_Management.llamacpp_comparison_lock import (
    ComparisonLockError,
    ComparisonRunLock,
)
from tldw_chatbook.LLM_Management.llamacpp_profile_comparison import (
    REVIEWED_BUILD,
    REVIEWED_BUNDLE_FINGERPRINT,
    REVIEWED_RELEASE_TAG,
    CapturedProfile,
    ComparisonError,
    ComparisonRequest,
    ComparisonSubmission,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import LlamaCppTuning
from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRef, RuntimeRepository
from tldw_chatbook.Model_Artifacts.service import ArtifactFile, ArtifactRef
from tldw_chatbook.Utils import local_process_pins
from tldw_chatbook.Utils.local_process_pins import ProcessPin

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Uses POSIX process groups")


def _app():
    return SimpleNamespace(
        _llm_server_lifecycle_lock=threading.RLock(),
        _llm_server_launch_claims={},
        call_from_thread=lambda call, *args: call(*args),
        screen_stack=[],
        llamacpp_server_process=None,
    )


def _request() -> ComparisonRequest:
    tuning = LlamaCppTuning(
        context_size=512,
        gpu_layers=0,
        threads=1,
        parallel=1,
        flash_attention="off",
        cache_type_k="f16",
        cache_type_v="f16",
        batch_size=64,
        ubatch_size=32,
    )
    return ComparisonRequest(
        RuntimeRef(runtime_id=str(uuid4()), fingerprint=REVIEWED_BUNDLE_FINGERPRINT),
        ArtifactRef("tiny-model", "verified", "f32"),
        CapturedProfile(tuning),
        CapturedProfile(replace(tuning, context_size=1024)),
    )


class _Runtime:
    installed_tag = REVIEWED_RELEASE_TAG
    checked_build = REVIEWED_BUILD

    def __init__(self, ref, directory, rechecks, repository):
        self.ref = ref
        self.repository = repository
        self.marker = ProcessPin.begin()
        self.working_directory = directory
        self.executable = directory / "llama-server"
        self.rechecks = rechecks
        self.closed = False
        self.purpose = None

    def revalidate(self, *, hash_contents):
        self.rechecks.append(hash_contents)

    def prepare_spawn(self, refs, *, purpose):
        assert len(refs) == 1
        self.purpose = purpose

    def record_child(self, pid):
        self.marker = self.marker.model_copy(
            update={"child_pid": pid, "child_birth": 13.0}
        )

    def close(self):
        self.closed = True


@pytest.fixture
def admitted(tmp_path, monkeypatch):
    monkeypatch.setattr(owners, "comparison_host_supported", lambda: True)
    monkeypatch.setattr(
        local_process_pins, "_machine_boot", lambda: ("a" * 64, "b" * 64)
    )
    path = tmp_path / "model.gguf"
    payload = make_gguf(architecture="llama")
    path.write_bytes(payload)
    app = _app()
    request = _request()
    root = tmp_path / "comparisons"
    rechecks = []
    runtimes = []
    model_preparations = []
    pinned = []

    def resolve(ref, *, require_selected=False):
        assert ref == request.runtime_ref
        assert require_selected == (not runtimes)
        runtime = _Runtime(ref, tmp_path, rechecks, repository)
        runtimes.append(runtime)
        return runtime

    repository = SimpleNamespace(
        has_retained_server=lambda **_kwargs: False, resolve_for_launch=resolve
    )
    artifact = ArtifactFile(
        path.name, len(payload), hashlib.sha256(payload).hexdigest()
    )
    lease = SimpleNamespace(
        handle=SimpleNamespace(
            single_model_file=artifact,
            closure=(request.model_ref,),
            model_paths=(path,),
            projector_path=None,
        ),
        close=lambda: model_preparations.append("closed"),
    )

    def acquire(ref, projector, *, cancelled):
        assert ref == request.model_ref and projector is None and not cancelled()
        model_preparations.append("leased")
        return lease

    def pin(leased, marker):
        assert leased is lease and marker.child_pid is None
        pinned.append(marker.claim_id)
        return SimpleNamespace(
            record_child=lambda child: pinned.append(child.child_pid),
            close=lambda: pinned.append("closed"),
        )

    service = SimpleNamespace(
        has_retained_local_server=lambda: False,
        acquire_llamacpp_artifacts=acquire,
        pin_local_server_artifacts=pin,
    )
    claim = lifecycle.reserve_server_launch(app, "llamacpp", purpose="comparison")
    assert claim is not None
    owner = owners.ComparisonOwner(app, claim, repository, lambda: service, root=root)
    return SimpleNamespace(
        app=app,
        request=request,
        root=root,
        owner=owner,
        claim=claim,
        runtimes=runtimes,
        model_preparations=model_preparations,
        pinned=pinned,
        rechecks=rechecks,
        path=path,
        lease=lease,
    )


def test_active_profile_lock_admits_shared_serving_and_blocks_comparison(tmp_path):
    root = tmp_path / "same-profile"
    first = ComparisonRunLock.acquire(exclusive=False, root=root)
    second = ComparisonRunLock.acquire(exclusive=False, root=root)
    try:
        with pytest.raises(ComparisonLockError, match="busy"):
            ComparisonRunLock.acquire(exclusive=True, root=root)
        different_profile = ComparisonRunLock.acquire(
            exclusive=True, root=tmp_path / "other-profile"
        )
        different_profile.close()
    finally:
        first.close()
        second.close()
    exclusive = ComparisonRunLock.acquire(exclusive=True, root=root)
    try:
        for request in (False, True):
            with pytest.raises(ComparisonLockError, match="busy"):
                ComparisonRunLock.acquire(exclusive=request, root=root)
    finally:
        exclusive.close()


@pytest.mark.asyncio
async def test_comparison_claim_never_publishes_serving_process_and_stops_before_worker(
    admitted,
):
    app = admitted.app
    assert lifecycle.reserve_server_launch(app, "llamacpp") is None
    process = SimpleNamespace(poll=lambda: None)
    assert not lifecycle.publish_server_process(
        app, "llamacpp", admitted.claim, process
    )
    assert not lifecycle.snapshot_claim_is_live(app, admitted.claim)
    assert lifecycle.server_process(app, "llamacpp") is None
    assert await lifecycle.stop_server_process(app, "llamacpp", "comparison")
    assert lifecycle.current_server_claim(app, "llamacpp") is None
    with pytest.raises(ComparisonError) as error:
        async with admitted.owner.open_run(
            admitted.request, time.monotonic() + 20, ComparisonSubmission()
        ):
            pytest.fail("The cancelled worker should never acquire resources.")
    assert error.value.code == "cancelled"
    assert admitted.runtimes == []


@pytest.mark.asyncio
async def test_comparison_refuses_modified_payload_before_spawn(admitted):
    admitted.path.write_bytes(bytes(admitted.path.stat().st_size))
    with pytest.raises(ComparisonError) as error:
        async with admitted.owner.open_run(
            admitted.request, time.monotonic() + 20, ComparisonSubmission()
        ):
            pytest.fail("A changed model was admitted.")
    assert error.value.code in {"input_changed", "unsupported"}
    assert admitted.model_preparations == ["leased", "closed"]
    assert admitted.runtimes[0].closed
    assert admitted.pinned == []
    assert lifecycle.current_server_claim(admitted.app, "llamacpp") is None


@pytest.mark.asyncio
async def test_comparison_holds_profile_and_outer_leases_through_final_verification(
    admitted, monkeypatch
):
    commands = []
    reaps = []
    next_port = iter((50110, 50111))
    monkeypatch.setattr(owners._ComparisonRun, "_next_port", lambda _: next(next_port))
    monkeypatch.setattr(
        owners,
        "DiagnosticPump",
        lambda *_: SimpleNamespace(drain_available=lambda: None, close=lambda: None),
    )

    def spawn(command, **options):
        commands.append((command, options))
        return SimpleNamespace(
            pid=300 + len(commands), stdout=BytesIO(), stderr=BytesIO()
        )

    async def ready(child, _deadline):
        assert child.runtime.purpose == "comparison"

    monkeypatch.setattr(owners.subprocess, "Popen", spawn)
    monkeypatch.setattr(owners._ComparisonChild, "ready", ready)
    monkeypatch.setattr(
        owners,
        "_stop_exact_child",
        lambda process, _marker: not reaps.append(process.pid),
    )
    monkeypatch.setenv("LLAMA_API_KEY", "ambient-credential")
    monkeypatch.setenv("LLAMA_ARG_PORT", "45280")
    deadline = time.monotonic() + 20
    async with admitted.owner.open_run(
        admitted.request, deadline, ComparisonSubmission()
    ) as run:
        for captured in (admitted.request.a, admitted.request.b):
            async with run.open_child(captured.tuning, deadline):
                assert lifecycle.server_process(admitted.app, "llamacpp") is None
            assert admitted.runtimes[-1].closed
            assert not admitted.runtimes[0].closed
            with pytest.raises(ComparisonLockError, match="busy"):
                ComparisonRunLock.acquire(exclusive=False, root=admitted.root)
        await run.verify_current()
        assert admitted.rechecks[-1] is True
        assert admitted.model_preparations == ["leased"]
        assert run.model_sha256 == admitted.lease.handle.single_model_file.sha256
    assert admitted.runtimes[0].closed
    assert admitted.model_preparations[-1] == "closed"
    assert reaps == [301, 302]
    assert admitted.pinned[1::3] == [301, 302]
    assert admitted.pinned[0] != admitted.pinned[3]
    a, b = [opts["env"]["LLAMA_API_KEY"] for _, opts in commands]
    assert a != b
    for command, options in commands:
        assert options["start_new_session"]
        assert "ambient-credential" not in str(options)
        assert "LLAMA_ARG_PORT" not in options["env"]
        assert "--no-slots" in command and "--cache-ram" in command
        assert "--fit" in command and "chatbook-comparison" in command
        assert options["env"]["LLAMA_API_KEY"] not in command


@pytest.mark.asyncio
async def test_unproved_exit_retains_comparison_until_exact_stop_retry(
    admitted, monkeypatch
):
    ready = asyncio.Event()
    allow_reap = False
    child = SimpleNamespace(pid=4242, stdout=BytesIO(), stderr=BytesIO())
    monkeypatch.setattr(owners._ComparisonRun, "_next_port", lambda _: 50112)
    monkeypatch.setattr(owners.subprocess, "Popen", lambda *_args, **_options: child)
    monkeypatch.setattr(
        owners,
        "DiagnosticPump",
        lambda *_: SimpleNamespace(drain_available=lambda: None, close=lambda: None),
    )
    monkeypatch.setattr(
        owners, "_stop_exact_child", lambda process, _: process is child and allow_reap
    )

    async def startup_probe(*_args):
        ready.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(owners._ComparisonChild, "_await_properties", startup_probe)
    submission = ComparisonSubmission()
    deadline = time.monotonic() + 20

    async def worker():
        async with admitted.owner.open_run(
            admitted.request, deadline, submission
        ) as run:
            async with run.open_child(admitted.request.a.tuning, deadline):
                pytest.fail("A cancelled child did not stop startup.")

    task = asyncio.create_task(worker())
    await asyncio.wait_for(ready.wait(), 5)
    assert not await lifecycle.stop_server_process(
        admitted.app, "llamacpp", "comparison"
    )
    with pytest.raises(ComparisonError) as error:
        await asyncio.wait_for(task, 5)
    assert error.value.code == "cleanup_pending"
    assert lifecycle.current_server_claim(admitted.app, "llamacpp") is admitted.claim
    assert not admitted.runtimes[0].closed
    assert admitted.model_preparations == ["leased"]
    with pytest.raises(ComparisonLockError, match="busy"):
        ComparisonRunLock.acquire(exclusive=False, root=admitted.root)
    allow_reap = True
    assert await lifecycle.stop_server_process(admitted.app, "llamacpp", "comparison")
    assert lifecycle.current_server_claim(admitted.app, "llamacpp") is None
    assert admitted.model_preparations[-1] == "closed"
    assert all(runtime.closed for runtime in admitted.runtimes)


def test_comparison_cleanup_never_signals_unrelated_process_group(monkeypatch):
    marker = ProcessPin.begin().model_copy(
        update={"child_pid": 1234, "child_birth": 129.0}
    )
    signals = []
    monkeypatch.setattr(owners.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(
        owners.os, "killpg", lambda pid, sig: signals.append((pid, sig))
    )
    monkeypatch.setattr(owners, "child_group_absent", lambda pid: True)
    monkeypatch.setattr(
        owners.psutil, "Process", lambda pid: SimpleNamespace(create_time=lambda: 120.0)
    )
    process = SimpleNamespace(pid=1234, poll=lambda: None, returncode=None)
    assert not owners._stop_exact_child(process, marker)
    assert signals == []
    process.poll = lambda: 0
    process.returncode = 0
    assert owners._stop_exact_child(process, marker)
    assert signals == []


def test_retained_comparison_intent_blocks_both_directions_until_retirement(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        local_process_pins, "_machine_boot", lambda: ("a" * 64, "b" * 64)
    )
    root = tmp_path / "runtimes"
    runtime = tmp_path / "external-server"
    runtime.write_text("#!/bin/sh\nexit 0\n")
    runtime.chmod(0o700)
    repo = RuntimeRepository(root)
    ref = repo.register_custom(runtime, expected_revision=0)
    use = repo.resolve_for_launch(ref)
    use.prepare_spawn([], purpose="comparison")
    assert repo.has_retained_server(include_serving=True)
    assert repo.has_retained_server(include_serving=False)
    use.close()
    assert not repo.has_retained_server(include_serving=False)

    use = repo.resolve_for_launch(ref)
    use.prepare_spawn([])
    assert repo.has_retained_server(include_serving=True)
    assert not repo.has_retained_server(include_serving=False)
    use.close()


def test_serving_worker_refuses_exclusive_comparison_before_source_io(
    tmp_path, monkeypatch
):
    from tldw_chatbook.LLM_Management import llamacpp_comparison_lock

    root = tmp_path / "comparisons"
    monkeypatch.setattr(
        llamacpp_comparison_lock, "comparison_host_supported", lambda: True
    )
    monkeypatch.setattr(llamacpp_comparison_lock, "comparison_root", lambda: root)
    monkeypatch.setattr(
        events,
        "open_local_gguf",
        lambda *_: pytest.fail("Opened model before lock admission"),
    )
    app = _app()
    claim = lifecycle.reserve_server_launch(app, "llamacpp")
    assert claim is not None
    selection = initial_gguf_selection("llamacpp", str(tmp_path / "model.gguf"))
    lock = ComparisonRunLock.acquire(exclusive=True, root=root)
    try:
        result = events.run_llamacpp_server_worker(
            app,
            "/runtime",
            "127.0.0.1",
            "8080",
            (),
            selection,
            claim,
            runtime_repository=RuntimeRepository(tmp_path / "runtimes"),
        )
        assert result == "llamacpp source preparation failed"
        assert lifecycle.current_server_claim(app, "llamacpp") is None
    finally:
        lock.close()
