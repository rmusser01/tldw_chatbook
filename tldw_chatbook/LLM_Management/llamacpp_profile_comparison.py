"""The reviewed native llama.cpp A/B workload and its private numeric evidence."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, ROUND_HALF_EVEN
from statistics import median
from threading import Event, Lock
from typing import Annotated, Literal, Protocol, Self
from uuid import uuid4

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from tldw_chatbook.Model_Artifacts import ArtifactRef
from tldw_chatbook.Utils.input_validation import StrictJSONError, strict_json_loads
from tldw_chatbook.Utils.local_process_pins import canonical_uuid4
from tldw_chatbook.Utils.private_http_logs import private_http_logs

from .llamacpp_diagnostics import DiagnosticSink
from .llamacpp_observations import ServingProperties
from .llamacpp_profiles import LlamaCppTuning, validate_llamacpp_profile_id
from .llamacpp_runtimes import RuntimeRef, RuntimeView

COMPARISON_PROTOCOL = "llamacpp-local-ab-v1"
COMPARISON_ALIAS = "chatbook-comparison"
COMPARISON_PROMPT = (
    "On a quiet morning, a gardener labels three pots: basil, mint, and thyme. "
    "Continue with a simple description of watering the plants."
)
COMPARISON_PROMPT_SHA256 = (
    "7eea514e69e41958751c16263a92f28cce74b3ee7e54f6281ccb18424f9ab5ca"
)
REVIEWED_RELEASE_TAG = "b13144"
REVIEWED_BUILD = "b13144 (279ba5e94)"
REVIEWED_BUNDLE_FINGERPRINT = (
    "f77e1f80e91d8d6935f21a3473a582040312ea6ab67f68bc508b67948d4dddd0"
)
MAX_COMPARISON_THREADS = 64
RUN_TIMEOUT_SECONDS = 20 * 60
STARTUP_TIMEOUT_SECONDS = 120
CLEANUP_RESERVE_SECONDS = 10
COMPLETION_TIMEOUT_SECONDS = 90

Arm = Literal["A", "B"]
SAMPLE_ORDER: tuple[Arm, ...] = ("A", "B", "B", "A", "B", "A", "A", "B")
_MIN_CONTEXT = 512
_MAX_CONTEXT = 4096
_MAX_BATCH = 1024
_TOKEN_BUDGET = 64
_MAX_PROMPT_TOKENS = _MAX_CONTEXT - _TOKEN_BUDGET
_MAX_DURATION_US = COMPLETION_TIMEOUT_SECONDS * 1_000_000
_MAX_STREAM_BYTES = 256 * 1024
_MAX_EVENT_BYTES = 16 * 1024
_MAX_EVENTS = 256
_LOOPBACK = re.compile(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})\Z")
_PAYLOAD = json.dumps(
    {
        "prompt": COMPARISON_PROMPT,
        "n_predict": _TOKEN_BUDGET,
        "temperature": 0,
        "seed": 1,
        "ignore_eos": True,
        "return_tokens": True,
        "cache_prompt": False,
        "stream": True,
        "id_slot": 0,
    },
    separators=(",", ":"),
).encode("utf-8")

_ERROR_MESSAGES = {
    "unsupported": "Choose the reviewed b13144 macOS arm64 CPU runtime and a verified managed text GGUF.",
    "invalid_profiles": (
        "Use explicit CPU settings for both arms: 512–4,096 context, one slot, zero GPU layers, "
        "Flash Attention off, f16 K/V, and positive threads, batch and microbatch within the displayed limits."
    ),
    "identical_profiles": "Choose different context, batch, microbatch or thread settings for A and B.",
    "input_changed": "The selected model or runtime changed during the comparison.",
    "busy": "The llama.cpp lifecycle is busy.",
    "failed": "The llama.cpp comparison could not complete.",
    "timeout": "The llama.cpp comparison reached its time limit.",
    "unverified_listener": "The comparison server listener could not be verified.",
    "cleanup_pending": "The comparison server has pending cleanup.",
    "cancelled": "Comparison cancelled.",
    "evidence_unavailable": "The runtime did not provide complete comparison evidence.",
    "effective_settings_unavailable": "The runtime's effective comparison settings could not be verified.",
    "workload_mismatch": "The two arms did not complete the same verified workload.",
    "storage_unavailable": "Private comparison history is unavailable.",
}


class ComparisonError(RuntimeError):
    """A fixed, safe comparison failure category."""

    def __init__(self, code: str) -> None:
        self.code = code if code in _ERROR_MESSAGES else "failed"
        self.message = _ERROR_MESSAGES[self.code]
        super().__init__(self.message)


class ComparisonSubmission:
    """Serialize cancellation against the private catalog commit."""

    def __init__(self) -> None:
        self._cancel = Event()
        self._lock = Lock()
        self._published = False
        self._deadline = float("inf")
        self._waiter: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None

    def is_cancelled(self) -> bool:
        """Return the current cooperative cancellation state."""
        return self._cancel.is_set()

    def check(self) -> None:
        """Refuse work once cancellation wins."""
        if self.is_cancelled():
            raise ComparisonError("cancelled")

    def _start(self, deadline: float) -> None:
        with self._lock:
            self.check()
            if self._deadline != float("inf") or self._published:
                raise ComparisonError("busy")
            self._deadline = deadline

    @property
    def published(self) -> bool:
        """Return whether the atomic commit won."""
        with self._lock:
            return self._published

    def cancel(self) -> bool:
        """Signal cancellation and return whether it preceded the commit."""
        with self._lock:
            if self._published:
                return False
            self._cancel.set()
            waiter = self._waiter
        if waiter is not None:
            loop, event = waiter
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(event.set)
        return True

    async def wait_cancelled(self) -> None:
        """Wait asynchronously for the active request's cancellation signal."""
        waiter = asyncio.get_running_loop(), asyncio.Event()
        with self._lock:
            if self.is_cancelled():
                return
            self._waiter = waiter
        try:
            await waiter[1].wait()
        finally:
            with self._lock:
                self._waiter = None

    @contextmanager
    def publication(self) -> Iterator[None]:
        """Guard only the atomic commit and its successful return."""
        with self._lock:
            self.check()
            _check_deadline(self._deadline)
            yield
            self._published = True


@dataclass(frozen=True, slots=True)
class CapturedProfile:
    """Immutable launch tuning with an optional saved profile identity."""

    tuning: LlamaCppTuning
    profile_id: str | None = None

    def __post_init__(self) -> None:
        if self.profile_id is not None:
            validate_llamacpp_profile_id(self.profile_id)


@dataclass(frozen=True, slots=True)
class ComparisonRequest:
    """Frozen inputs selected once for both arms."""

    runtime_ref: RuntimeRef
    model_ref: ArtifactRef
    a: CapturedProfile
    b: CapturedProfile
    protocol: str = COMPARISON_PROTOCOL


def runtime_supports_comparison(runtime: RuntimeView | None) -> bool:
    """Check the path-free registry view of the reviewed installed bundle."""
    return bool(
        runtime
        and runtime.status == "executable"
        and runtime.release_tag == REVIEWED_RELEASE_TAG
        and runtime.build == REVIEWED_BUILD
        and runtime.ref.fingerprint == REVIEWED_BUNDLE_FINGERPRINT
    )


def _supports_tuning(tuning: LlamaCppTuning, thread_limit: int) -> bool:
    return (
        type(tuning) is LlamaCppTuning
        and tuning.context_size is not None
        and _MIN_CONTEXT <= tuning.context_size <= _MAX_CONTEXT
        and tuning.threads is not None
        and 1 <= tuning.threads <= thread_limit
        and tuning.batch_size is not None
        and tuning.ubatch_size is not None
        and 1
        <= tuning.ubatch_size
        <= tuning.batch_size
        <= min(_MAX_BATCH, tuning.context_size)
        and tuning.parallel == 1
        and tuning.gpu_layers == 0
        and tuning.flash_attention == "off"
        and tuning.cache_type_k == tuning.cache_type_v == "f16"
    )


def _check_refs(runtime_ref: RuntimeRef, model_ref: ArtifactRef) -> None:
    if (
        type(runtime_ref) is not RuntimeRef
        or runtime_ref.fingerprint != REVIEWED_BUNDLE_FINGERPRINT
        or type(runtime_ref.runtime_id) is not str
        or type(model_ref) is not ArtifactRef
        or any(len(value) > 255 for value in model_ref.to_dict().values())
    ):
        raise ComparisonError("unsupported")
    try:
        canonical_uuid4(runtime_ref.runtime_id)
    except ValueError:
        raise ComparisonError("unsupported") from None


def validate_comparison(request: ComparisonRequest) -> None:
    """Validate both captured profiles and canonical inputs before acquiring a child."""
    if request.protocol != COMPARISON_PROTOCOL:
        raise ComparisonError("unsupported")
    _check_refs(request.runtime_ref, request.model_ref)
    thread_limit = min(MAX_COMPARISON_THREADS, os.cpu_count() or 1)
    if not all(
        _supports_tuning(arm.tuning, thread_limit) for arm in (request.a, request.b)
    ):
        raise ComparisonError("invalid_profiles")
    if request.a.tuning == request.b.tuning:
        raise ComparisonError("identical_profiles")


def tuning_sha256(tuning: LlamaCppTuning) -> str:
    """Hash the canonical typed tuning without depending on a profile name."""
    canonical = json.dumps(asdict(tuning), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class _Evidence(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        revalidate_instances="always",
        hide_input_in_errors=True,
    )


_Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_DurationUs = Annotated[int, Field(ge=1, le=_MAX_DURATION_US)]
_Zero = Annotated[int, Field(ge=0, le=0)]
_One = Annotated[int, Field(ge=1, le=1)]
_Context = Annotated[int, Field(ge=_MIN_CONTEXT, le=_MAX_CONTEXT)]
_Batch = Annotated[int, Field(ge=1, le=_MAX_BATCH)]
_Threads = Annotated[int, Field(ge=1, le=MAX_COMPARISON_THREADS)]
_PromptTokens = Annotated[int, Field(ge=1, le=_MAX_PROMPT_TOKENS)]


class EffectiveSettings(_Evidence):
    """Complete CPU settings attested for one live measured child."""

    context_size: _Context
    context_per_slot: _Context
    parallel: _One
    batch_size: _Batch
    ubatch_size: _Batch
    threads: _Threads
    threads_batch: _Threads
    gpu_layers: _Zero
    flash_attention: Literal["off"]
    cache_type_k: Literal["f16"]
    cache_type_v: Literal["f16"]
    device: Literal["none"]
    backend: Literal["cpu"]

    def matches(self, tuning: LlamaCppTuning) -> bool:
        """Require exact agreement with the admitted arm and common controls."""
        return (
            self.context_size == self.context_per_slot == tuning.context_size
            and self.threads == self.threads_batch == tuning.threads
            and self.batch_size == tuning.batch_size
            and self.ubatch_size == tuning.ubatch_size
            and self.parallel == tuning.parallel
            and self.gpu_layers == tuning.gpu_layers
            and self.flash_attention == tuning.flash_attention
            and self.cache_type_k == tuning.cache_type_k
            and self.cache_type_v == tuning.cache_type_v
        )


def read_effective_settings(
    diagnostics: DiagnosticSink, properties: ServingProperties
) -> EffectiveSettings:
    """Join exact child startup evidence to its checked native serving properties."""
    cpu = diagnostics.cpu_qualification_settings()
    facts = diagnostics.startup_facts()
    if (
        cpu is None
        or "context_per_slot" in facts.conflicted
        or facts.context_per_slot not in (None, properties.per_slot)
    ):
        raise ComparisonError("effective_settings_unavailable")
    settings = dict(cpu)
    if settings["threads_batch"] != facts.threads_batch:
        raise ComparisonError("effective_settings_unavailable")
    try:
        return EffectiveSettings.model_validate(
            {
                **settings,
                "context_size": facts.context_total,
                "context_per_slot": properties.per_slot,
                "parallel": properties.slots,
                "gpu_layers": facts.gpu_layers,
                "device": facts.device,
                "backend": facts.backend,
            }
        )
    except ValidationError:
        raise ComparisonError("effective_settings_unavailable") from None


class ArmEvidence(_Evidence):
    """Canonical captured and effective tuning for an arm."""

    profile: CapturedProfile
    effective: EffectiveSettings
    tuning_sha256: _Digest

    @model_validator(mode="after")
    def _match_tuning(self) -> Self:
        if (
            not _supports_tuning(self.profile.tuning, MAX_COMPARISON_THREADS)
            or self.tuning_sha256 != tuning_sha256(self.profile.tuning)
            or not self.effective.matches(self.profile.tuning)
        ):
            raise ValueError("invalid arm evidence")
        return self


class WorkloadEvidence(_Evidence):
    """Validated per-request counts with no content."""

    prompt_tokens: _PromptTokens
    generated_tokens: Annotated[int, Field(ge=_TOKEN_BUDGET, le=_TOKEN_BUDGET)]
    cached_tokens: _Zero


class CompletionEvidence(WorkloadEvidence):
    """A fully checked request with the durations used in measured samples."""

    ttft_us: _DurationUs
    prompt_us: _DurationUs
    decode_us: _DurationUs

    def workload(self) -> WorkloadEvidence:
        """Retain only the counts needed to verify a warmup matched the work."""
        return WorkloadEvidence(
            prompt_tokens=self.prompt_tokens,
            generated_tokens=self.generated_tokens,
            cached_tokens=self.cached_tokens,
        )


class SampleEvidence(_Evidence):
    """The warmup and measurement performed in one fresh process."""

    block: Annotated[int, Field(ge=1, le=4)]
    position: Annotated[int, Field(ge=1, le=2)]
    arm: Arm
    warmup: WorkloadEvidence
    measured: CompletionEvidence


class ComparisonResult(_Evidence):
    """A complete, comparable run whose raw values can reproduce its summary."""

    result_id: str
    started_at: datetime
    finished_at: datetime
    duration_us: Annotated[int, Field(ge=1, le=RUN_TIMEOUT_SECONDS * 1_000_000)]
    protocol: Literal["llamacpp-local-ab-v1"]
    prompt_sha256: Literal[
        "7eea514e69e41958751c16263a92f28cce74b3ee7e54f6281ccb18424f9ab5ca"
    ]
    order_version: _One
    os: Literal["darwin"]
    architecture: Literal["arm64"]
    backend: Literal["cpu"]
    requested_tokens: Annotated[int, Field(ge=_TOKEN_BUDGET, le=_TOKEN_BUDGET)]
    temperature: _Zero
    seed: _One
    ignore_eos: Literal[True]
    return_tokens: Literal[True]
    stream: Literal[True]
    cache_prompt: Literal[False]
    cache_ram_mib: _Zero
    slot: _Zero
    warmups_per_sample: _One
    runtime_ref: RuntimeRef
    runtime_build: Literal["b13144 (279ba5e94)"]
    model_ref: ArtifactRef
    model_sha256: _Digest
    a: ArmEvidence
    b: ArmEvidence
    samples: Annotated[tuple[SampleEvidence, ...], Field(min_length=8, max_length=8)]

    _result_id = field_validator("result_id")(canonical_uuid4)

    @field_validator(
        "ignore_eos", "return_tokens", "stream", "cache_prompt", mode="before"
    )
    @classmethod
    def _strict_bool(cls, value: object) -> object:
        if type(value) is not bool:
            raise ValueError("invalid workload flag")
        return value

    @field_validator("started_at", "finished_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        if value.utcoffset() != timedelta(0):
            raise ValueError("expected a UTC timestamp")
        # Wall clocks can move backwards. Monotonic duration is authoritative.
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _verify_evidence(self) -> Self:
        try:
            _check_refs(self.runtime_ref, self.model_ref)
        except ComparisonError:
            raise ValueError("unsupported comparison identities") from None
        if self.a.profile.tuning == self.b.profile.tuning:
            raise ValueError("identical arms")
        budget = (
            min(self.a.effective.context_size, self.b.effective.context_size)
            - _TOKEN_BUDGET
        )
        expected_prompt = self.samples[0].warmup.prompt_tokens
        if expected_prompt > budget:
            raise ValueError("prompt exceeds context budget")
        for index, sample in enumerate(self.samples):
            if (
                (sample.block, sample.position, sample.arm)
                != (index // 2 + 1, index % 2 + 1, SAMPLE_ORDER[index])
                or sample.warmup.prompt_tokens != expected_prompt
                or sample.measured.prompt_tokens != expected_prompt
            ):
                raise ValueError("sample order or workload mismatch")
        return self

    @classmethod
    def from_run(
        cls,
        request: ComparisonRequest,
        *,
        result_id: str,
        started_at: datetime,
        finished_at: datetime,
        duration_us: int,
        model_sha256: str,
        a: ArmEvidence,
        b: ArmEvidence,
        samples: tuple[SampleEvidence, ...],
    ) -> Self:
        """Assemble a comparable record with the pinned protocol provenance."""
        return cls(
            result_id=result_id,
            started_at=started_at,
            finished_at=finished_at,
            duration_us=duration_us,
            protocol=COMPARISON_PROTOCOL,
            prompt_sha256=COMPARISON_PROMPT_SHA256,
            order_version=1,
            os="darwin",
            architecture="arm64",
            backend="cpu",
            requested_tokens=_TOKEN_BUDGET,
            temperature=0,
            seed=1,
            ignore_eos=True,
            return_tokens=True,
            stream=True,
            cache_prompt=False,
            cache_ram_mib=0,
            slot=0,
            warmups_per_sample=1,
            runtime_ref=request.runtime_ref,
            runtime_build=REVIEWED_BUILD,
            model_ref=request.model_ref,
            model_sha256=model_sha256,
            a=a,
            b=b,
            samples=samples,
        )

    def summary(self) -> ComparisonSummary:
        """Derive statistics from the four measured completions in each arm."""
        a = _summarize_arm(
            [sample.measured for sample in self.samples if sample.arm == "A"]
        )
        b = _summarize_arm(
            [sample.measured for sample in self.samples if sample.arm == "B"]
        )
        return ComparisonSummary(
            a=a,
            b=b,
            delta=MetricDelta(
                ttft_ms=b.ttft_ms.median - a.ttft_ms.median,
                prompt_tps=b.prompt_tps.median - a.prompt_tps.median,
                decode_tps=b.decode_tps.median - a.decode_tps.median,
            ),
        )


@dataclass(frozen=True, slots=True)
class MetricSummary:
    median: float
    minimum: float
    maximum: float


@dataclass(frozen=True, slots=True)
class MetricDelta:
    ttft_ms: float
    prompt_tps: float
    decode_tps: float


@dataclass(frozen=True, slots=True)
class ArmSummary:
    ttft_ms: MetricSummary
    prompt_tps: MetricSummary
    decode_tps: MetricSummary


@dataclass(frozen=True, slots=True)
class ComparisonSummary:
    a: ArmSummary
    b: ArmSummary
    delta: MetricDelta


def _metric_summary(values: list[float]) -> MetricSummary:
    return MetricSummary(median(values), min(values), max(values))


def _summarize_arm(measured: list[CompletionEvidence]) -> ArmSummary:
    return ArmSummary(
        ttft_ms=_metric_summary([sample.ttft_us / 1000 for sample in measured]),
        prompt_tps=_metric_summary(
            [sample.prompt_tokens * 1_000_000 / sample.prompt_us for sample in measured]
        ),
        decode_tps=_metric_summary(
            [
                sample.generated_tokens * 1_000_000 / sample.decode_us
                for sample in measured
            ]
        ),
    )


@dataclass(frozen=True, slots=True)
class ComparisonProgress:
    index: int
    arm: Arm
    phase: Literal["starting", "warmup", "measuring", "cleanup"]


@dataclass(frozen=True, slots=True)
class ComparisonOutcome:
    result: ComparisonResult | None = None
    code: str | None = None
    reason: str | None = None

    @property
    def summary(self) -> ComparisonSummary | None:
        return self.result.summary() if self.result else None

    @property
    def delta(self) -> MetricDelta | None:
        summary = self.summary
        return summary.delta if summary else None


def summarize_comparison(result: ComparisonResult) -> ComparisonOutcome:
    """Expose a summary only after checking complete comparable evidence."""
    try:
        return ComparisonOutcome(result=ComparisonResult.model_validate(result))
    except ValidationError:
        return ComparisonOutcome(
            code="workload_mismatch", reason=_ERROR_MESSAGES["workload_mismatch"]
        )


class _ComparisonChild(Protocol):
    @property
    def base_url(self) -> str: ...

    @property
    def credential(self) -> str: ...

    @property
    def effective(self) -> EffectiveSettings: ...

    async def verify_current(self) -> None: ...


class _ComparisonRun(Protocol):
    @property
    def model_sha256(self) -> str: ...

    def open_child(
        self, tuning: LlamaCppTuning, deadline: float
    ) -> AbstractAsyncContextManager[_ComparisonChild]: ...

    async def verify_current(self) -> None: ...


class _ComparisonOwner(Protocol):
    def open_run(
        self,
        request: ComparisonRequest,
        deadline: float,
        submission: ComparisonSubmission,
    ) -> AbstractAsyncContextManager[_ComparisonRun]: ...


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise ComparisonError("timeout")


def _normalize_duration_us(value: Decimal, maximum: int = _MAX_DURATION_US) -> int:
    if not value.is_finite() or not 0 < value <= maximum:
        raise ComparisonError("evidence_unavailable")
    micros = int(value.to_integral_value(rounding=ROUND_HALF_EVEN))
    if micros < 1:
        raise ComparisonError("evidence_unavailable")
    return micros


def _wire_duration(value: object) -> int:
    if type(value) not in (int, float):
        raise ComparisonError("evidence_unavailable")
    return _normalize_duration_us(Decimal(str(value)) * 1000)


def _elapsed_us(start_ns: int, end_ns: int) -> int:
    return _normalize_duration_us(
        Decimal(end_ns - start_ns) / 1000, RUN_TIMEOUT_SECONDS * 1_000_000
    )


def _wire_counter(
    payload: dict[str, object], field: str, minimum: int, maximum: int
) -> int:
    value = payload.get(field)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ComparisonError("evidence_unavailable")
    return value


def _terminal_completion(
    frame: dict[str, object],
    first_token_ns: int | None,
    token_count: int,
    streamed_prompt_tokens: int | None,
) -> CompletionEvidence:
    _wire_counter(frame, "id_slot", 0, 0)
    _wire_counter(frame, "index", 0, 0)
    if (
        frame.get("model") != COMPARISON_ALIAS
        or frame.get("tokens") != []
        or type(frame.get("truncated")) is not bool
    ):
        raise ComparisonError("evidence_unavailable")
    timings = frame.get("timings")
    if not isinstance(timings, dict):
        raise ComparisonError("evidence_unavailable")
    prompt_tokens = _wire_counter(timings, "prompt_n", 1, _MAX_PROMPT_TOKENS)
    generated_tokens = _wire_counter(timings, "predicted_n", 0, _TOKEN_BUDGET)
    cached_tokens = _wire_counter(timings, "cache_n", 0, _MAX_PROMPT_TOKENS)
    if (
        frame.get("stop_type") != "limit"
        or frame["truncated"]
        or generated_tokens != _TOKEN_BUDGET
        or generated_tokens != token_count
        or cached_tokens != 0
        or streamed_prompt_tokens != prompt_tokens
        or _wire_counter(frame, "tokens_evaluated", 1, _MAX_PROMPT_TOKENS)
        != prompt_tokens
        or _wire_counter(frame, "tokens_predicted", 0, _TOKEN_BUDGET)
        != generated_tokens
    ):
        raise ComparisonError("workload_mismatch")
    if first_token_ns is None:
        raise ComparisonError("evidence_unavailable")
    return CompletionEvidence(
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        cached_tokens=cached_tokens,
        ttft_us=_normalize_duration_us(Decimal(first_token_ns) / 1000),
        prompt_us=_wire_duration(timings.get("prompt_ms")),
        decode_us=_wire_duration(timings.get("predicted_ms")),
    )


def _decode_frame(payload: bytes) -> dict[str, object]:
    try:
        frame = strict_json_loads(payload.decode("utf-8"), max_depth=12, max_nodes=1024)
    except (UnicodeDecodeError, StrictJSONError):
        raise ComparisonError("evidence_unavailable") from None
    if not isinstance(frame, dict):
        raise ComparisonError("evidence_unavailable")
    return frame


def _has_generated_token(frame: dict[str, object]) -> bool:
    # Native b13144 emits -1 in partials and reports the serving slot at stop.
    _wire_counter(frame, "id_slot", -1, -1)
    _wire_counter(frame, "index", 0, 0)
    if "model" in frame and frame["model"] != COMPARISON_ALIAS:
        raise ComparisonError("evidence_unavailable")
    tokens = frame.get("tokens")
    if not isinstance(tokens, list) or len(tokens) > 1:
        raise ComparisonError("evidence_unavailable")
    if not tokens:
        return False
    if type(tokens[0]) is not int or not 0 <= tokens[0] < 2**31:
        raise ComparisonError("evidence_unavailable")
    return True


async def read_completion(
    response: httpx.Response,
    started_ns: int,
    *,
    clock_ns: Callable[[], int] = time.monotonic_ns,
) -> CompletionEvidence:
    """Validate a bounded native SSE response and retain only typed numeric evidence."""
    media_type = (
        response.headers.get("content-type", "").partition(";")[0].strip().lower()
    )
    if (
        response.status_code != 200
        or media_type != "text/event-stream"
        or response.headers.get("content-encoding", "identity").lower() != "identity"
    ):
        raise ComparisonError("evidence_unavailable")

    buffered = bytearray()
    received_bytes = 0
    frames = 0
    token_count = 0
    prompt_tokens = None
    first_token_ns = None
    result = None
    payload = None
    async for chunk in response.aiter_raw():
        received_ns = clock_ns()
        received_bytes += len(chunk)
        if received_bytes > _MAX_STREAM_BYTES:
            raise ComparisonError("evidence_unavailable")
        buffered.extend(chunk)
        while (newline := buffered.find(b"\n")) != -1:
            if newline + 1 > _MAX_EVENT_BYTES:
                raise ComparisonError("evidence_unavailable")
            line = bytes(buffered[:newline]).removesuffix(b"\r")
            del buffered[: newline + 1]
            if line:
                if payload is not None or (
                    line != b":" and not line.startswith(b"data: ")
                ):
                    raise ComparisonError("evidence_unavailable")
                payload = line if line == b":" else line[6:]
                continue

            frames += 1
            if payload is None or frames > _MAX_EVENTS or result is not None:
                raise ComparisonError("evidence_unavailable")
            if payload == b":":
                # The pinned server can ping while waiting for a task result.
                payload = None
                continue

            frame = _decode_frame(payload)
            payload = None
            if frame.get("stop") is True:
                result = _terminal_completion(
                    frame, first_token_ns, token_count, prompt_tokens
                )
                del frame
                continue
            if frame.get("stop") is not False:
                raise ComparisonError("evidence_unavailable")
            has_token = _has_generated_token(frame)
            token_count += has_token
            evaluated = _wire_counter(frame, "tokens_evaluated", 1, _MAX_PROMPT_TOKENS)
            predicted = _wire_counter(frame, "tokens_predicted", 0, _TOKEN_BUDGET)
            del frame
            if predicted != token_count or prompt_tokens not in (None, evaluated):
                raise ComparisonError("workload_mismatch")
            prompt_tokens = evaluated
            if has_token and first_token_ns is None:
                first_token_ns = received_ns - started_ns
        if len(buffered) >= _MAX_EVENT_BYTES:
            raise ComparisonError("evidence_unavailable")
    if result is None or payload is not None or buffered:
        raise ComparisonError("evidence_unavailable")
    return result


async def _post_completion(child: _ComparisonChild) -> CompletionEvidence:
    base_url = child.base_url
    match = _LOOPBACK.fullmatch(base_url)
    if match is None or int(match[1]) > 65535:
        raise ComparisonError("unverified_listener")
    with private_http_logs():
        async with httpx.AsyncClient(
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(connect=2.0, read=30.0, write=2.0, pool=2.0),
        ) as client:
            request = client.build_request(
                "POST",
                f"{base_url}/completion",
                content=_PAYLOAD,
                headers={
                    "accept": "text/event-stream",
                    "accept-encoding": "identity",
                    "authorization": f"Bearer {child.credential}",
                    "connection": "close",
                    "content-type": "application/json",
                },
            )
            started_ns = time.monotonic_ns()
            response = await client.send(request, stream=True)
            try:
                return await read_completion(response, started_ns)
            finally:
                await response.aclose()


async def request_completion(
    child: _ComparisonChild, deadline: float, submission: ComparisonSubmission
) -> CompletionEvidence:
    """Submit one fixed request over a fresh private connection to the exact child."""
    submission.check()
    phase_deadline = min(deadline, time.monotonic() + COMPLETION_TIMEOUT_SECONDS)
    try:
        async with asyncio.timeout(max(0.0, phase_deadline - time.monotonic())):
            await child.verify_current()
            submission.check()
            request = asyncio.create_task(_post_completion(child))
            cancelled = asyncio.create_task(submission.wait_cancelled())
            try:
                await asyncio.wait(
                    (request, cancelled), return_when=asyncio.FIRST_COMPLETED
                )
                submission.check()
                evidence = request.result()
            finally:
                request.cancel()
                cancelled.cancel()
                await asyncio.gather(request, cancelled, return_exceptions=True)
            await child.verify_current()
            submission.check()
            _check_deadline(phase_deadline)
            return evidence
    except (TimeoutError, httpx.TimeoutException):
        raise ComparisonError("timeout") from None
    except httpx.HTTPError:
        raise ComparisonError("evidence_unavailable") from None


async def _publish_result(
    publish: Callable[[ComparisonResult, ComparisonSubmission], object],
    result: ComparisonResult,
    submission: ComparisonSubmission,
) -> None:
    write = asyncio.create_task(asyncio.to_thread(publish, result, submission))
    # Keep the owner and leases until the worker reports whether rename won.
    while not write.done():
        try:
            await asyncio.shield(write)
        except asyncio.CancelledError:
            submission.cancel()
        except Exception:
            break
    try:
        write.result()
    except ComparisonError:
        if not submission.published:
            raise
    except Exception:
        if not submission.published:
            raise ComparisonError("storage_unavailable") from None
    if not submission.published:
        submission.check()
        raise ComparisonError("storage_unavailable")


async def run_comparison(
    request: ComparisonRequest,
    owner: _ComparisonOwner,
    submission: ComparisonSubmission,
    *,
    progress: Callable[[ComparisonProgress], None] | None = None,
    publish: Callable[[ComparisonResult, ComparisonSubmission], object] | None = None,
) -> ComparisonOutcome:
    """Run eight serial fresh children and publish only fully verified evidence."""
    started_at = datetime.now(UTC)
    start_ns = time.monotonic_ns()
    deadline = time.monotonic() + RUN_TIMEOUT_SECONDS - CLEANUP_RESERVE_SECONDS
    result = None

    def update(
        index: int,
        arm: Arm,
        phase: Literal["starting", "warmup", "measuring", "cleanup"],
    ) -> None:
        if progress is not None:
            progress(ComparisonProgress(index + 1, arm, phase))

    try:
        submission._start(deadline)
        validate_comparison(request)
        async with owner.open_run(request, deadline, submission) as run:
            arms: dict[Arm, CapturedProfile] = {"A": request.a, "B": request.b}
            effective: dict[Arm, ArmEvidence] = {}
            samples = []
            prompt_tokens = None
            context_a, context_b = (
                request.a.tuning.context_size,
                request.b.tuning.context_size,
            )
            assert context_a is not None and context_b is not None
            prompt_budget = min(context_a, context_b) - _TOKEN_BUDGET
            for index, label in enumerate(SAMPLE_ORDER):
                submission.check()
                _check_deadline(deadline)
                profile = arms[label]
                ready_deadline = min(
                    deadline, time.monotonic() + STARTUP_TIMEOUT_SECONDS
                )
                update(index, label, "starting")
                async with run.open_child(profile.tuning, ready_deadline) as child:
                    try:
                        observed = child.effective
                        if not observed.matches(profile.tuning) or (
                            label in effective
                            and effective[label].effective != observed
                        ):
                            raise ComparisonError("effective_settings_unavailable")
                        effective[label] = ArmEvidence(
                            profile=profile,
                            effective=observed,
                            tuning_sha256=tuning_sha256(profile.tuning),
                        )
                        update(index, label, "warmup")
                        warmup = await request_completion(child, deadline, submission)
                        if prompt_tokens is None:
                            prompt_tokens = warmup.prompt_tokens
                        if (
                            prompt_tokens > prompt_budget
                            or warmup.prompt_tokens != prompt_tokens
                        ):
                            raise ComparisonError("workload_mismatch")
                        update(index, label, "measuring")
                        measured = await request_completion(child, deadline, submission)
                        if measured.prompt_tokens != prompt_tokens:
                            raise ComparisonError("workload_mismatch")
                        samples.append(
                            SampleEvidence(
                                block=index // 2 + 1,
                                position=index % 2 + 1,
                                arm=label,
                                warmup=warmup.workload(),
                                measured=measured,
                            )
                        )
                    finally:
                        update(index, label, "cleanup")

            submission.check()
            _check_deadline(deadline)
            await run.verify_current()
            submission.check()
            _check_deadline(deadline)
            result = ComparisonResult.from_run(
                request,
                result_id=str(uuid4()),
                started_at=started_at,
                finished_at=datetime.now(UTC),
                duration_us=_elapsed_us(start_ns, time.monotonic_ns()),
                model_sha256=run.model_sha256,
                a=effective["A"],
                b=effective["B"],
                samples=tuple(samples),
            )
            if publish is not None:
                await _publish_result(publish, result, submission)
        return ComparisonOutcome(result=result)
    except asyncio.CancelledError:
        submission.cancel()
        error = ComparisonError("cancelled")
    except ComparisonError as exc:
        error = exc
    except ValidationError:
        error = ComparisonError("evidence_unavailable")
    if submission.published and result is not None:
        return ComparisonOutcome(result=result)
    return ComparisonOutcome(code=error.code, reason=error.message)
