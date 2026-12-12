"""Generation-bound fit projection and prompt-cache compatibility regressions."""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import httpx
import pytest

from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    ServerLaunchClaim,
)
from tldw_chatbook.LLM_Management import snapshot_service
from tldw_chatbook.LLM_Management.llamacpp_connection import (
    SERVED_MODEL_NAME,
    LlamaCppConnectionTarget,
)
from tldw_chatbook.LLM_Management.llamacpp_diagnostics import DiagnosticSink
from tldw_chatbook.LLM_Management.llamacpp_fit import FitCapability
from tldw_chatbook.LLM_Management.llamacpp_observations import (
    ServingProperties,
    observe_owned_properties,
    project_effective_settings,
)
from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRef
from tldw_chatbook.LLM_Management.snapshot_admission import (
    finalize_launch,
    owned_runtime_values,
    prepare_launch,
)
from tldw_chatbook.LLM_Management.snapshot_client import SnapshotClient
from tldw_chatbook.LLM_Management.snapshot_models import (
    ReadinessObservation,
    SlotObservation,
    SnapshotError,
)
from tldw_chatbook.LLM_Management.snapshot_settings import SnapshotPreferences
from tldw_chatbook.LLM_Management.snapshot_store import SnapshotStore
from tldw_chatbook.Utils.local_process_pins import ProcessPin

_REVIEWED_FINGERPRINT = (
    "f77e1f80e91d8d6935f21a3473a582040312ea6ab67f68bc508b67948d4dddd0"
)
_LOGS = {
    "threads": "cmn  common_param: system_info: n_threads = 2 (n_threads_batch = 2) / 8",
    "unchanged": (
        "common_params_fit_impl: will leave 4096 >= 1024 MiB of free device memory, "
        "no changes needed"
    ),
    "success": "common_fit_params: successfully fit params to free device memory",
    "gpu": "load_tensors: offloaded 6/6 layers to GPU",
    "context": "llama_context: n_ctx                 = 2048",
    "seq": "llama_context: n_ctx_seq             = 2048",
    "batch": "llama_context: n_batch               = 64",
    "ubatch": "llama_context: n_ubatch              = 64",
    "flash": "llama_context: flash_attn            = disabled",
    "cache": "llama_kv_cache: size = 1.25 MiB, K (f16): 0.62 MiB, V (f16): 0.62 MiB",
    "metal": "sched_reserve:      MTL0 compute buffer size =     4.58 MiB",
    "cpu": "sched_reserve:        CPU compute buffer size =     0.58 MiB",
}


@pytest.fixture
def launch(tmp_path):
    runtime, model = tmp_path / "llama-server", tmp_path / "model.gguf"
    runtime.write_bytes(b"runtime")
    runtime.chmod(0o700)
    model.write_bytes(b"GGUF")
    ref = RuntimeRef(runtime_id=str(uuid4()), fingerprint=_REVIEWED_FINGERPRINT)
    claim = ServerLaunchClaim("llamacpp")
    claim._runtime_ref = ref
    claim._runtime_revalidate = lambda: None
    claim._fit_capability = FitCapability(
        ref, "b13144 (279ba5e94)", "--fit", metal_devices=("MTL0",)
    )
    claim._diagnostics = DiagnosticSink()
    claim._process_pin = ProcessPin.begin()
    args = (
        str(runtime),
        "--model",
        str(model),
        "--alias",
        SERVED_MODEL_NAME,
        "--fit",
        "on",
        "--device",
        "MTL0",
        "--batch-size",
        "64",
        "--no-mmproj",
    )
    descriptor = prepare_launch(args, {}, claim, "owned-fit")
    assert descriptor.disabled_reason is None
    return descriptor, model


def _report(sink, *, omit=()):
    for name, line in _LOGS.items():
        if name not in omit:
            sink.feed_startup_line(("0.00.221.410 I " + line).encode())


def _readiness(model, *, per_slot=2048, slots=2, alias=SERVED_MODEL_NAME):
    return ReadinessObservation(
        slots=tuple(
            SlotObservation(
                slot_id=index,
                busy=False,
                tokens=None,
                context_size=per_slot,
                observed_at=1.0,
            )
            for index in range(slots)
        ),
        build_info="b13144-279ba5e94",
        model_path=str(model),
        model_alias=alias,
        context_per_slot=per_slot,
        total_slots=slots,
        runtime_values=(),
    )


def test_effective_fit_projection_keeps_total_context_distinct_from_slots(launch):
    descriptor, _ = launch
    sink = descriptor.claim._diagnostics
    _report(sink)

    facts = project_effective_settings(sink, ServingProperties(2048, 2))

    assert (facts.context_total, facts.per_slot, facts.slots) == (2048, 2048, 2)
    assert facts.gpu_layers == 6
    assert facts.device == "MTL0"
    assert facts.backend == "accelerator"
    assert (facts.threads, facts.threads_batch) == (2, 2)
    assert facts.fit_result == "succeeded"


@pytest.mark.parametrize(
    ("omit", "alias", "per_slot", "compatible"),
    [
        ((), SERVED_MODEL_NAME, 2048, True),
        (("ubatch",), SERVED_MODEL_NAME, 2048, False),
        (("unchanged",), SERVED_MODEL_NAME, 2048, False),
        ((), "foreign-model", 2048, False),
        ((), SERVED_MODEL_NAME, 1024, False),
    ],
)
def test_fit_snapshot_requires_every_runtime_value(
    launch, omit, alias, per_slot, compatible
):
    descriptor, model = launch
    _report(descriptor.claim._diagnostics, omit=omit)
    current = _readiness(model, per_slot=per_slot, alias=alias)
    current = current.model_copy(
        update={"runtime_values": owned_runtime_values(descriptor, current)}
    )

    finalized = finalize_launch(descriptor, current)

    assert (finalized.compatibility is not None) is compatible
    if compatible:
        state = dict(finalized.compatibility.state_settings)
        assert state["ctx-size"] == "2048"
        assert state["gpu-layers"] == "6"
        assert state["effective-slot-contexts"] == "0:2048,1:2048"


def test_fit_cannot_verify_requested_values_that_disagree_with_child(launch):
    descriptor, model = launch
    sink = descriptor.claim._diagnostics
    _report(sink, omit={"batch"})
    sink.feed_startup_line(b"llama_context: n_batch = 32")
    observation = _readiness(model)

    proven = owned_runtime_values(descriptor, observation)
    assert "batch-size" not in dict(proven)
    finalized = finalize_launch(
        descriptor, observation.model_copy(update={"runtime_values": proven})
    )

    assert "batch-size" in finalized.disabled_reason


async def _save_and_wait(service):
    changed = asyncio.Event()
    detach = service.subscribe(changed.set)
    try:
        service.start_save(0)
        async with asyncio.timeout(5):
            while service.view().operation_id is not None:
                changed.clear()
                await changed.wait()
    finally:
        detach()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalidate_at", ["listener", "restore", "save_commit"])
async def test_exact_fit_proof_fences_requests_and_retires_stale_evidence(
    launch, tmp_path, monkeypatch, invalidate_at
):
    descriptor, model = launch
    sink = descriptor.claim._diagnostics
    _report(sink, omit={"ubatch"})
    store = SnapshotStore(tmp_path / "snapshots")
    working = store.prepare_launch_directory(descriptor.launch_id)
    calls = []
    listener = False

    async def transport(request):
        route = (request.method, request.url.path)
        calls.append(route)
        if route == ("GET", "/health"):
            return httpx.Response(200, json={"status": "ok"})
        if route == ("GET", "/props"):
            return httpx.Response(
                200,
                json={
                    "build_info": "b13144-279ba5e94",
                    "model_path": str(model),
                    "model_alias": SERVED_MODEL_NAME,
                    "default_generation_settings": {"n_ctx": 2048},
                    "total_slots": 1,
                },
            )
        if route == ("GET", "/slots"):
            return httpx.Response(
                200, json=[{"id": 0, "is_processing": False, "n_ctx": 2048}]
            )
        assert route == ("POST", "/slots/0")
        filename = json.loads(request.content)["filename"]
        (working / filename).write_bytes(b"cache")
        if invalidate_at == "save_commit":
            sink.feed_startup_line(b"llama_context: n_ctx = 1024")
        return httpx.Response(
            200,
            json={"id_slot": 0, "filename": filename, "n_saved": 7, "n_written": 5},
        )

    monkeypatch.setattr(
        snapshot_service,
        "SnapshotClient",
        lambda source: SnapshotClient(source, transport=httpx.MockTransport(transport)),
    )
    monkeypatch.setattr(
        snapshot_service,
        "load_snapshot_preferences",
        lambda: SnapshotPreferences(enabled=True),
    )
    service = snapshot_service.LlamaCppSnapshotService(
        store,
        lambda current: (
            current is descriptor.claim and not current.cancel_event.is_set()
        ),
        owns_listener=lambda marker, _url: (
            marker is descriptor.claim._process_pin and listener
        ),
    )
    service.attach(descriptor)
    try:
        await service.refresh()
        assert calls == []
        assert "listener" in service.view().disabled_reason

        listener = True
        await service.refresh()
        assert "ubatch-size" in service.view().disabled_reason
        with pytest.raises(SnapshotError):
            service.start_save(0)

        sink.feed_startup_line(_LOGS["ubatch"].encode())
        await service.refresh()
        assert service.view().status == "idle"
        assert service.view().disabled_reason is None
        if invalidate_at == "restore":
            await _save_and_wait(service)
            (saved,) = service.view().catalog.records
            sink.feed_startup_line(b"llama_context: n_ctx = 1024")
            with pytest.raises(SnapshotError):
                service.start_restore(saved.snapshot_id, 0)
            assert service.view().snapshot_compatibility == (
                (saved.snapshot_id, "unknown"),
            )
            assert calls.count(("POST", "/slots/0")) == 1
        elif invalidate_at == "listener":
            listener = False
            await service.refresh()
            listener = True
            await service.refresh()
            assert service.view().status == "unavailable"
            assert ("POST", "/slots/0") not in calls
        else:
            await _save_and_wait(service)
            assert ("POST", "/slots/0") in calls
            assert not service.view().catalog.records
            assert not tuple(working.glob("*.bin"))
        assert service.view().disabled_reason
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_owned_properties_drop_result_if_listener_changes(launch, monkeypatch):
    from tldw_chatbook.LLM_Management import llamacpp_observations as module

    descriptor, _ = launch
    marker = descriptor.claim._process_pin
    target = LlamaCppConnectionTarget(
        descriptor.base_url, SERVED_MODEL_NAME, "lab_process", 1
    )
    checks = iter((True, False))
    monkeypatch.setattr(
        module,
        "owns_llamacpp_listener",
        lambda seen, _url: seen is marker and next(checks),
    )
    monkeypatch.setattr(module, "check_url_or_raise", lambda *a, **kw: None)

    def props(request):
        assert request.url.path == "/props"
        return httpx.Response(
            200,
            json={
                "model_alias": SERVED_MODEL_NAME,
                "default_generation_settings": {"n_ctx": 2048},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(props)) as client:
        assert (
            await observe_owned_properties(
                target, marker, current=lambda: True, client=client
            )
            is None
        )
