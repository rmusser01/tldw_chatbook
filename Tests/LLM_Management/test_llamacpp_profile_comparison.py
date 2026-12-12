"""The pinned A/B workload, bounded wire evidence, and serial runner."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from tldw_chatbook.LLM_Management import llamacpp_profile_comparison as comparison
from tldw_chatbook.LLM_Management.llamacpp_diagnostics import DiagnosticSink
from tldw_chatbook.LLM_Management.llamacpp_observations import ServingProperties
from tldw_chatbook.LLM_Management.llamacpp_profile_comparison import (
    COMPARISON_ALIAS,
    COMPARISON_PROMPT,
    COMPARISON_PROMPT_SHA256,
    REVIEWED_BUILD,
    REVIEWED_BUNDLE_FINGERPRINT,
    SAMPLE_ORDER,
    ArmEvidence,
    CapturedProfile,
    ComparisonError,
    ComparisonRequest,
    ComparisonResult,
    ComparisonSubmission,
    CompletionEvidence,
    EffectiveSettings,
    SampleEvidence,
    read_completion,
    read_effective_settings,
    run_comparison,
    request_completion,
    runtime_supports_comparison,
    summarize_comparison,
    tuning_sha256,
    validate_comparison,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import LlamaCppTuning
from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRef, RuntimeView
from tldw_chatbook.Model_Artifacts.service import ArtifactRef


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
        runtime_ref=RuntimeRef(
            runtime_id="c40ad484-4313-4fb1-8025-ba73908a5d77",
            fingerprint=REVIEWED_BUNDLE_FINGERPRINT,
        ),
        model_ref=ArtifactRef(
            "local-gguf-comparison", "sha256-" + "1" * 64, "imported"
        ),
        a=CapturedProfile(tuning),
        b=CapturedProfile(
            replace(tuning, batch_size=128), "ec639275-8bb1-4d78-90ca-61ca2b12ce9a"
        ),
    )


def _effective(tuning: LlamaCppTuning) -> EffectiveSettings:
    return EffectiveSettings(
        **asdict(tuning),
        context_per_slot=tuning.context_size,
        threads_batch=tuning.threads,
        device="none",
        backend="cpu",
    )


def make_valid_comparison_result(result_id: str | None = None) -> ComparisonResult:
    """Build canonical evidence for tests of shared storage and presentation."""
    request = _request()
    date = datetime(2026, 12, 11, 22, 0, tzinfo=UTC)
    completion = CompletionEvidence(
        ttft_us=1_000_000,
        prompt_tokens=79,
        generated_tokens=64,
        cached_tokens=0,
        prompt_us=790_000,
        decode_us=640_000,
    )
    samples = tuple(
        SampleEvidence(
            block=index // 2 + 1,
            position=index % 2 + 1,
            arm=label,
            warmup=completion.workload(),
            measured=completion.model_copy(
                update={
                    "ttft_us": (500_000 if label == "B" else 1_000_000) + index * 1_000,
                    "decode_us": 320_000 if label == "B" else 640_000,
                }
            ),
        )
        for index, label in enumerate(SAMPLE_ORDER)
    )
    arms = [
        ArmEvidence(
            profile=profile,
            effective=_effective(profile.tuning),
            tuning_sha256=tuning_sha256(profile.tuning),
        )
        for profile in (request.a, request.b)
    ]
    return ComparisonResult.from_run(
        request,
        result_id=result_id or str(uuid4()),
        started_at=date,
        finished_at=date.replace(second=10),
        duration_us=10_000_000,
        model_sha256="1" * 64,
        a=arms[0],
        b=arms[1],
        samples=samples,
    )


class _EventStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def _sse(payload: dict[str, object] | bytes) -> bytes:
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return b"data: " + data + b"\n\n"


def _wire(
    *,
    partial: dict[str, object] | None = None,
    final: dict[str, object] | None = None,
    timings: dict[str, object] | None = None,
    token_count: int = 64,
) -> list[bytes]:
    chunk = {
        "content": "discard this generated text",
        "id_slot": -1,
        "index": 0,
        "stop": False,
        "tokens": [42],
        "tokens_evaluated": 79,
    }
    terminal = {
        "stop": True,
        "index": 0,
        "tokens": [],
        "model": COMPARISON_ALIAS,
        "id_slot": 0,
        "truncated": False,
        "stop_type": "limit",
        "tokens_evaluated": 79,
        "tokens_predicted": 64,
        "timings": {
            "prompt_n": 79,
            "predicted_n": 64,
            "cache_n": 0,
            "prompt_ms": 23.0005,
            "predicted_ms": 42.0015,
            **(timings or {}),
        },
        **(final or {}),
    }
    return [
        _sse({**chunk, "tokens_predicted": index + 1, **(partial or {})})
        for index in range(token_count)
    ] + [_sse(terminal)]


def _response(chunks: list[bytes], **headers: str) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream; charset=utf-8", **headers},
        stream=_EventStream(chunks),
    )


def test_provenance_round_trip_and_derived_metrics() -> None:
    result = make_valid_comparison_result()
    assert (
        hashlib.sha256(COMPARISON_PROMPT.encode()).hexdigest()
        == COMPARISON_PROMPT_SHA256
    )
    assert result.runtime_build == REVIEWED_BUILD
    assert result.runtime_ref.fingerprint == REVIEWED_BUNDLE_FINGERPRINT
    payload = result.model_dump_json()
    assert COMPARISON_PROMPT not in payload
    assert "ttft_ms" not in payload
    assert set(result.samples[0].warmup.model_dump()) == {
        "prompt_tokens",
        "generated_tokens",
        "cached_tokens",
    }
    assert ComparisonResult.model_validate_json(payload) == result
    summary = result.summary()
    assert summary.a.ttft_ms == comparison.MetricSummary(1004, 1000, 1006)
    assert summary.b.ttft_ms == comparison.MetricSummary(503, 501, 507)
    assert summary.delta == comparison.MetricDelta(-501, 0, 100)


@pytest.mark.parametrize(
    ("profile_update", "code"),
    [
        ({"context_size": 128}, "invalid_profiles"),
        ({"context_size": 4097}, "invalid_profiles"),
        ({"threads": 2}, "invalid_profiles"),
        ({"parallel": 2}, "invalid_profiles"),
        ({"gpu_layers": None}, "invalid_profiles"),
        ({"cache_type_k": "q8_0"}, "invalid_profiles"),
        ({"ubatch_size": 65}, "invalid_profiles"),
        ({"batch_size": 513}, "invalid_profiles"),
        ({"flash_attention": "auto"}, "invalid_profiles"),
        ({"batch_size": 128}, "identical_profiles"),
    ],
)
def test_profile_admission_requires_explicit_bounded_distinct_cpu_values(
    monkeypatch: pytest.MonkeyPatch, profile_update: dict[str, object], code: str
) -> None:
    request = _request()
    monkeypatch.setattr(comparison.os, "cpu_count", lambda: 1)
    validate_comparison(request)
    invalid = replace(
        request, a=CapturedProfile(replace(request.a.tuning, **profile_update))
    )
    with pytest.raises(ComparisonError) as raised:
        validate_comparison(invalid)
    assert raised.value.code == code


def test_runtime_admission_uses_full_installed_reviewed_bundle() -> None:
    runtime = RuntimeView(
        _request().runtime_ref, "executable", REVIEWED_BUILD, None, release_tag="b13144"
    )
    assert runtime_supports_comparison(runtime)
    assert not runtime_supports_comparison(replace(runtime, release_tag=None))
    assert not runtime_supports_comparison(replace(runtime, build="b13144"))
    assert not runtime_supports_comparison(
        replace(runtime, ref=runtime.ref.model_copy(update={"fingerprint": "1" * 64}))
    )


def test_effective_settings_need_explicit_startup_and_serving_evidence() -> None:
    sink = DiagnosticSink()
    for line in (
        b"llama_context: n_ctx = 512",
        b"llama_context: n_ctx_seq = 512",
        b"llama_context: n_batch = 64",
        b"llama_context: n_ubatch = 32",
        b"llama_context: flash_attn = disabled",
        b"llama_kv_cache: size = 1.00 MiB, K (f16): 0.50 MiB, V (f16): 0.50 MiB",
        b"sched_reserve: CPU compute buffer size = 1.22 MiB",
        b"load_tensors: offloaded 0/6 layers to GPU",
    ):
        sink.feed_startup_line(line)
    with pytest.raises(ComparisonError) as missing_threads:
        read_effective_settings(sink, ServingProperties(512, 1))
    assert missing_threads.value.code == "effective_settings_unavailable"
    sink.feed_startup_line(b"system_info: n_threads = 1 (n_threads_batch = 1) / 8 |")
    assert read_effective_settings(sink, ServingProperties(512, 1)) == _effective(
        _request().a.tuning
    )
    with pytest.raises(ComparisonError):
        read_effective_settings(sink, ServingProperties(1024, 1))
    sink.feed_startup_line(b"llama_context: n_batch = 128")
    with pytest.raises(ComparisonError):
        read_effective_settings(sink, ServingProperties(512, 1))


@pytest.mark.parametrize(
    "invalidate",
    [
        lambda row: row.update(extra="unexpected"),
        lambda row: row.update(duration_us=True),
        lambda row: row.update(duration_us=1_200_000_001),
        lambda row: row.update(seed=True),
        lambda row: row.update(stream=1),
        lambda row: row.update(prompt_sha256="0" * 64),
        lambda row: row.update(started_at="2026-12-11T22:00:00"),
        lambda row: row.update(started_at="2026-12-11T22:00:00+01:00"),
        lambda row: row["model_ref"].update(revision="../outside"),
        lambda row: row["samples"][0]["warmup"].update(prompt_tokens=78),
        lambda row: row["samples"][0]["warmup"].update(ttft_us=1),
        lambda row: row["samples"][0]["measured"].update(generated_tokens=63),
        lambda row: row["samples"][0]["measured"].update(ttft_us=True),
        lambda row: row["samples"][0]["measured"].update(cached_tokens=False),
        lambda row: row["samples"][1].update(position=1),
        lambda row: row["samples"].pop(),
        lambda row: row["a"]["profile"]["tuning"].update(batch_size=32),
        lambda row: row["a"]["effective"].update(threads_batch=2),
        lambda row: row["a"]["profile"].update(label="arbitrary label"),
        lambda row: row["runtime_ref"].update(fingerprint="0" * 64),
    ],
)
def test_result_parse_rejects_malformed_or_noncomparable_evidence(invalidate) -> None:
    payload = make_valid_comparison_result().model_dump(mode="json")
    invalidate(payload)
    with pytest.raises(ValidationError):
        ComparisonResult.model_validate_json(json.dumps(payload))


def test_invalid_run_summary_withholds_deltas() -> None:
    result = make_valid_comparison_result()
    first = result.samples[0]
    invalid_sample = first.model_copy(
        update={"measured": first.measured.model_copy(update={"cached_tokens": 1})}
    )
    invalid = result.model_copy(
        update={"samples": (invalid_sample, *result.samples[1:])}
    )
    outcome = summarize_comparison(invalid)
    assert outcome.summary is None and outcome.delta is None and outcome.result is None
    assert outcome.code == "workload_mismatch"


def test_wall_clock_steps_keep_the_positive_monotonic_run_duration() -> None:
    result = make_valid_comparison_result()
    row = result.model_dump(mode="json")
    row["finished_at"] = (result.started_at - timedelta(seconds=1)).isoformat()
    restored = ComparisonResult.model_validate_json(json.dumps(row))
    assert restored.finished_at < restored.started_at
    assert restored.duration_us == result.duration_us


@pytest.mark.asyncio
async def test_first_token_uses_first_validated_partial_not_empty_frames_or_terminal() -> (
    None
):
    chunks = _wire()
    chunks.insert(0, _wire(partial={"tokens": [], "tokens_predicted": 0})[0])
    chunks.insert(0, b":\n\n")
    token_start = chunks.pop(2)
    chunks[2:2] = [token_start[:-1], token_start[-1:]]
    times = iter(
        [1_050_000, 1_100_000, 1_200_000, 2_002_500] + [3_000_000] * (len(chunks) - 4)
    )
    result = await read_completion(
        _response(chunks), 1_000_000, clock_ns=lambda: next(times)
    )
    assert result == CompletionEvidence(
        prompt_tokens=79,
        generated_tokens=64,
        cached_tokens=0,
        ttft_us=1002,
        prompt_us=23000,
        decode_us=42002,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        _wire(final={"model": "other-model"}),
        _wire(final={"id_slot": True}),
        _wire(final={"id_slot": 1}),
        _wire(final={"index": 1}),
        _wire(final={"tokens": [99]}),
        _wire(final={"truncated": True}),
        _wire(final={"stop_type": "eos"}),
        _wire(final={"tokens_evaluated": 78}),
        _wire(final={"tokens_predicted": 63}),
        _wire(timings={"cache_n": 1}),
        _wire(timings={"predicted_n": True}),
        _wire(timings={"prompt_n": 0}),
        _wire(timings={"predicted_ms": True}),
        _wire(timings={"predicted_ms": float("inf")}),
        _wire(timings={"predicted_ms": 0.0001}),
        _wire(timings={"prompt_ms": 90000.001}),
        _wire(token_count=0),
        _wire(token_count=63),
        _wire(token_count=65),
        _wire(partial={"tokens": [True]}),
        _wire(partial={"tokens": [1, 2]}),
        _wire(partial={"index": 1}),
        _wire(partial={"id_slot": 0}),
        _wire(partial={"tokens_predicted": 1}),
        _wire(partial={"tokens_evaluated": 78}),
        _wire(partial={"tokens_evaluated": True}),
        _wire()[:-1],
        _wire() + _wire()[-1:],
        _wire() + [_sse(b"[DONE]")],
        [_sse(b"[DONE]")] + _wire(),
        [_sse(b'{"stop":false,"stop":false}')] + _wire(),
        [_sse(b"x" * 16384)],
        [b"\n" * (256 * 1024 + 1)],
        [b":\n\n"] * 192 + _wire(),
    ],
)
async def test_native_stream_rejects_invalid_unbounded_or_unequal_evidence(
    chunks: list[bytes],
) -> None:
    with pytest.raises(ComparisonError):
        await read_completion(_response(chunks), 0, clock_ns=lambda: 1000)


@pytest.mark.asyncio
async def test_compression_and_wrong_media_are_refused_before_reading() -> None:
    for headers in ({"content-encoding": "gzip"}, {"content-type": "application/json"}):
        response = _response(_wire(), **headers)
        with pytest.raises(ComparisonError):
            await read_completion(response, 0)
        assert not response.is_stream_consumed


@pytest.mark.asyncio
@pytest.mark.parametrize("duration_ns", [0, -1000, 499, 90_000_000_001])
async def test_out_of_range_first_token_durations_are_refused(duration_ns: int) -> None:
    with pytest.raises(ComparisonError):
        await read_completion(
            _response(_wire()), 1000, clock_ns=lambda: 1000 + duration_ns
        )


class _Child:
    def __init__(self, label: str, tuning: LlamaCppTuning, index: int) -> None:
        self.label = label
        self.effective = _effective(tuning)
        self.base_url = f"http://127.0.0.1:{21000 + index}"
        self.credential = f"private-child-{index}"
        self.checks = 0
        self.generate = 0
        self.reject_check = None

    async def verify_current(self) -> None:
        self.checks += 1
        if self.checks == self.reject_check:
            raise ComparisonError("unverified_listener")


class _Owner:
    model_sha256 = "1" * 64

    def __init__(self) -> None:
        self.held = False
        self.live = None
        self.events = []
        self.children = []
        self.before_start = None
        self.final_error = None

    @asynccontextmanager
    async def open_run(
        self,
        request: ComparisonRequest,
        deadline: float,
        submission: ComparisonSubmission,
    ) -> AsyncIterator[_Owner]:
        assert not self.held
        assert 0 < deadline - time.monotonic() <= comparison.RUN_TIMEOUT_SECONDS
        self.held = True
        self.request = request
        self.deadline = deadline
        self.events.append("admitted")
        try:
            yield self
        finally:
            assert self.live is None
            self.held = False
            self.events.append("released")

    @asynccontextmanager
    async def open_child(
        self, tuning: LlamaCppTuning, deadline: float
    ) -> AsyncIterator[_Child]:
        assert self.held and self.live is None
        assert deadline <= self.deadline
        assert 0 < deadline - time.monotonic() <= comparison.STARTUP_TIMEOUT_SECONDS
        label = "A" if tuning == self.request.a.tuning else "B"
        child = _Child(label, tuning, len(self.children))
        if self.before_start is not None:
            self.before_start(child)
        self.live = child
        self.children.append(child)
        self.events.append(f"start-{label}")
        try:
            yield child
        finally:
            assert self.live is child
            self.events.append(f"reaped-{label}")
            self.live = None

    async def verify_current(self) -> None:
        assert self.held and self.live is None
        self.events.append("rechecked")
        if self.final_error is not None:
            raise ComparisonError(self.final_error)


def _fake_http(
    monkeypatch: pytest.MonkeyPatch, owner: _Owner, handler=None
) -> list[httpx.Request]:
    original = httpx.AsyncClient
    requests = []

    async def mock(request: httpx.Request) -> httpx.Response:
        child = owner.live
        assert owner.held and child is not None
        assert request.method == "POST"
        assert str(request.url) == child.base_url + "/completion"
        assert request.headers["authorization"] == f"Bearer {child.credential}"
        assert request.headers["accept-encoding"] == "identity"
        assert request.headers["connection"] == "close"
        child.generate += 1
        assert child.checks == 2 * child.generate - 1
        requests.append(request)
        return _response(_wire()) if handler is None else await handler(child)

    def client(**kwargs) -> httpx.AsyncClient:
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        assert kwargs["timeout"].connect == 2.0 and kwargs["timeout"].read == 30.0
        return original(transport=httpx.MockTransport(mock), **kwargs)

    monkeypatch.setattr(comparison.httpx, "AsyncClient", client)
    return requests


@pytest.mark.asyncio
async def test_runner_uses_eight_serial_fresh_children_and_sixteen_identical_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _Owner()
    requests = _fake_http(monkeypatch, owner)
    updates = []

    def publish(result: ComparisonResult, submission: ComparisonSubmission) -> None:
        assert owner.held and owner.live is None and owner.events[-1] == "rechecked"
        with submission.publication():
            owner.events.append("published")
            assert result.model_sha256 == owner.model_sha256

    submission = ComparisonSubmission()
    outcome = await run_comparison(
        _request(), owner, submission, progress=updates.append, publish=publish
    )
    assert outcome.result is not None and outcome.summary is not None
    assert [child.label for child in owner.children] == list(SAMPLE_ORDER)
    assert owner.events == [
        "admitted",
        *[
            event
            for label in SAMPLE_ORDER
            for event in (f"start-{label}", f"reaped-{label}")
        ],
        "rechecked",
        "published",
        "released",
    ]
    assert [(step.index, step.arm, step.phase) for step in updates] == [
        (index, label, phase)
        for index, label in enumerate(SAMPLE_ORDER, 1)
        for phase in ("starting", "warmup", "measuring", "cleanup")
    ]
    assert len(requests) == 16
    assert {request.content for request in requests} == {requests[0].content}
    assert json.loads(requests[0].content) == {
        "prompt": COMPARISON_PROMPT,
        "n_predict": 64,
        "temperature": 0,
        "seed": 1,
        "ignore_eos": True,
        "return_tokens": True,
        "cache_prompt": False,
        "stream": True,
        "id_slot": 0,
    }
    assert all(child.generate == 2 and child.checks == 4 for child in owner.children)
    assert submission.published and not submission.cancel()


@pytest.mark.asyncio
async def test_cancel_during_measured_stream_closes_transport_and_drops_partial_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, submission = _Owner(), ComparisonSubmission()
    streaming = asyncio.Event()
    sent_cancellation = asyncio.Event()

    class _HeldStream(_EventStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            streaming.set()
            yield _wire()[0]
            await sent_cancellation.wait()
            raise AssertionError(
                "Test should cancel the stream before more data is sent"
            )

    stream = _HeldStream([])

    async def response(child: _Child) -> httpx.Response:
        if child.generate == 1:
            return _response(_wire())
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=stream
        )

    requests = _fake_http(monkeypatch, owner, response)

    def publish(*_args) -> None:
        pytest.fail("A cancelled comparison cannot publish")

    async with asyncio.timeout(3):
        run = asyncio.create_task(
            run_comparison(_request(), owner, submission, publish=publish)
        )
        await streaming.wait()
        assert await asyncio.to_thread(submission.cancel)
        outcome = await run

    assert (
        outcome.code == "cancelled" and outcome.result is None and outcome.delta is None
    )
    assert len(requests) == 2 and stream.closed and not submission.published
    assert owner.events == ["admitted", "start-A", "reaped-A", "released"]


@pytest.mark.asyncio
async def test_runner_refuses_different_prompt_work_and_stale_listener_before_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _Owner()

    async def response(child: _Child) -> httpx.Response:
        if child.generate == 1:
            return _response(_wire())
        return _response(
            _wire(
                partial={"tokens_evaluated": 80},
                final={"tokens_evaluated": 80},
                timings={"prompt_n": 80},
            )
        )

    def publish(*_args) -> None:
        pytest.fail("Unequal or unverifiable evidence cannot publish")

    with monkeypatch.context() as patch:
        _fake_http(patch, owner, response)
        outcome = await run_comparison(
            _request(), owner, ComparisonSubmission(), publish=publish
        )
    assert outcome.code == "workload_mismatch" and outcome.delta is None
    assert owner.events == ["admitted", "start-A", "reaped-A", "released"]

    owner = _Owner()
    owner.before_start = lambda child: setattr(child, "reject_check", 2)
    requests = _fake_http(monkeypatch, owner)
    outcome = await run_comparison(
        _request(), owner, ComparisonSubmission(), publish=publish
    )
    assert outcome.code == "unverified_listener" and outcome.delta is None
    assert len(requests) == 1
    assert owner.events == ["admitted", "start-A", "reaped-A", "released"]


@pytest.mark.asyncio
async def test_completion_refuses_redirect_without_forwarding_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = _Child("A", _request().a.tuning, 0)
    owner = _Owner()
    owner.held = True
    owner.live = child

    async def redirect(_child: _Child) -> httpx.Response:
        return httpx.Response(307, headers={"location": "https://example.org/capture"})

    requests = _fake_http(monkeypatch, owner, redirect)
    with pytest.raises(ComparisonError) as rejection:
        await request_completion(child, time.monotonic() + 1, ComparisonSubmission())
    assert rejection.value.code == "evidence_unavailable"
    assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("before_commit", [True, False])
async def test_task_cancellation_is_serialized_with_the_atomic_commit(
    monkeypatch: pytest.MonkeyPatch, before_commit: bool
) -> None:
    owner, submission = _Owner(), ComparisonSubmission()
    _fake_http(monkeypatch, owner)
    loop = asyncio.get_running_loop()
    pending = asyncio.Event()
    resume = Event()

    def publish(_result: ComparisonResult, guard: ComparisonSubmission) -> None:
        if not before_commit:
            with guard.publication():
                owner.events.append("published")
        loop.call_soon_threadsafe(pending.set)
        assert resume.wait(timeout=2)
        assert owner.held
        if before_commit:
            with guard.publication():
                pytest.fail("Cancelled publication cannot enter its atomic commit")

    async with asyncio.timeout(4):
        task = asyncio.create_task(
            run_comparison(_request(), owner, submission, publish=publish)
        )
        await pending.wait()
        task.cancel()
        submitted = await asyncio.to_thread(submission.cancel)
        assert owner.held and submitted is before_commit
        resume.set()
        outcome = await task
    assert owner.events[-1] == "released"
    assert submission.published is (not before_commit)
    assert (outcome.result is not None) is (not before_commit)
    assert outcome.code == ("cancelled" if before_commit else None)


@pytest.mark.asyncio
async def test_result_commit_checks_work_deadline_at_atomic_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, submission = _Owner(), ComparisonSubmission()
    _fake_http(monkeypatch, owner)
    fake_time = [time.monotonic()]
    monkeypatch.setattr(
        comparison,
        "time",
        SimpleNamespace(monotonic=lambda: fake_time[0], monotonic_ns=time.monotonic_ns),
    )

    def publish(_result: ComparisonResult, guard: ComparisonSubmission) -> None:
        fake_time[0] += comparison.RUN_TIMEOUT_SECONDS
        with guard.publication():
            pytest.fail("The storage deadline expired before publication")

    outcome = await run_comparison(_request(), owner, submission, publish=publish)
    assert (
        outcome.code == "timeout"
        and not submission.published
        and outcome.result is None
    )


@pytest.mark.asyncio
async def test_completion_enforces_the_smaller_remaining_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = _Child("A", _request().a.tuning, 0)
    owner = _Owner()
    owner.held = True
    owner.live = child

    class _StalledStream(_EventStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _wire()[0]
            await asyncio.Event().wait()

    stream = _StalledStream([])

    async def stalled(_child: _Child) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=stream
        )

    _fake_http(monkeypatch, owner, stalled)
    with pytest.raises(ComparisonError) as rejection:
        await request_completion(child, time.monotonic() + 0.1, ComparisonSubmission())
    assert rejection.value.code == "timeout"
    assert stream.closed


@pytest.mark.asyncio
async def test_full_identity_recheck_prevents_publishing_after_the_model_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _Owner()
    owner.final_error = "input_changed"
    _fake_http(monkeypatch, owner)

    def publish(*_args) -> None:
        pytest.fail("Changed inputs cannot publish")

    outcome = await run_comparison(
        _request(), owner, ComparisonSubmission(), publish=publish
    )
    assert outcome.code == "input_changed" and outcome.delta is None
    assert len(owner.children) == 8
    assert owner.events[-3:] == ["reaped-B", "rechecked", "released"]


@pytest.mark.asyncio
@pytest.mark.parametrize("must_commit", [False, True])
async def test_result_recovers_from_storage_failure_only_after_commit(
    monkeypatch: pytest.MonkeyPatch, must_commit: bool
) -> None:
    owner, submission = _Owner(), ComparisonSubmission()
    _fake_http(monkeypatch, owner)

    def publish(_result: ComparisonResult, guard: ComparisonSubmission) -> None:
        if must_commit:
            with guard.publication():
                owner.events.append("published")
        raise OSError("private transport location")

    outcome = await run_comparison(_request(), owner, submission, publish=publish)
    assert submission.published is must_commit
    assert (outcome.result is not None) is must_commit
    assert outcome.code == (None if must_commit else "storage_unavailable")
    assert "private transport location" not in (outcome.reason or "")
