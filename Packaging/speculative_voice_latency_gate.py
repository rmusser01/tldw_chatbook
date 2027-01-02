"""Wall-clock latency gate for speculative voice."""

from __future__ import annotations

import asyncio
import math
import statistics
import time
from typing import Any, Callable

from tldw_chatbook.Audio.duplex_contracts import DrainReceipt, DuplexMode
from tldw_chatbook.Audio.rolling_transcript import TranscriptRevision
from tldw_chatbook.Chat.console_speculative_voice import (
    AdmittedSpeechFrame,
    AttemptOutputDelta,
    AttemptPlaybackStarted,
    SpeculativeTurnCoordinator,
    SpeculativeVoiceState,
)
from tldw_chatbook.Chat.console_voice_attempts import AttemptCleanupOutcome


LATENCY_TRIALS = 40
_DEFAULT_EAGERNESS_MS = 700
_TRIAL_TIMEOUT_S = 5.0


class _PerfCounterHandle:
    def __init__(self, handle: asyncio.TimerHandle) -> None:
        self._handle = handle

    def cancel(self) -> None:
        self._handle.cancel()


class _PerfCounterScheduler:
    """Real monotonic wall-clock scheduler backed by asyncio event-loop timers."""

    @property
    def now_ns(self) -> int:
        return time.perf_counter_ns()

    def call_at_ns(
        self,
        deadline_ns: int,
        callback: Callable[[], None],
    ) -> _PerfCounterHandle:
        delay_seconds = max(0, deadline_ns - self.now_ns) / 1_000_000_000
        return _PerfCounterHandle(
            asyncio.get_running_loop().call_later(delay_seconds, callback)
        )


class _Effects:
    def __init__(
        self,
        *,
        dispatch_delay_ms: float = 0.0,
        abort_delay_ms: float = 0.0,
    ) -> None:
        self._dispatch_delay_s = max(0.0, float(dispatch_delay_ms)) / 1_000.0
        self._abort_delay_s = max(0.0, float(abort_delay_ms)) / 1_000.0
        self.dispatches: list[tuple[int, int, str]] = []
        self.aborts: list[tuple[int, int]] = []
        self._dispatch_queue: asyncio.Queue[tuple[int, int, str]] = asyncio.Queue()
        self._abort_queue: asyncio.Queue[tuple[int, int]] = asyncio.Queue()
        self._pending_timers: list[asyncio.TimerHandle] = []

    def _record_dispatch(self, attempt_epoch: int, transcript: str) -> None:
        entry = (time.perf_counter_ns(), attempt_epoch, transcript)
        self.dispatches.append(entry)
        self._dispatch_queue.put_nowait(entry)

    def _record_abort(self, attempt_epoch: int) -> None:
        entry = (time.perf_counter_ns(), attempt_epoch)
        self.aborts.append(entry)
        self._abort_queue.put_nowait(entry)

    def dispatch_attempt(
        self,
        *,
        turn_id: str,
        attempt_epoch: int,
        transcript: str,
    ) -> None:
        del turn_id
        if self._dispatch_delay_s > 0.0:
            handle = asyncio.get_running_loop().call_later(
                self._dispatch_delay_s,
                self._record_dispatch,
                attempt_epoch,
                transcript,
            )
            self._pending_timers.append(handle)
        else:
            self._record_dispatch(attempt_epoch, transcript)

    def fence_attempt(self, _attempt_epoch: int) -> None:
        return None

    def cancel_attempt(
        self,
        _attempt_epoch: int,
    ) -> asyncio.Future[AttemptCleanupOutcome]:
        future = asyncio.get_running_loop().create_future()
        future.set_result(AttemptCleanupOutcome.CLEAN)
        return future

    def abort_output(self, attempt_epoch: int) -> None:
        if self._abort_delay_s > 0.0:
            handle = asyncio.get_running_loop().call_later(
                self._abort_delay_s,
                self._record_abort,
                attempt_epoch,
            )
            self._pending_timers.append(handle)
        else:
            self._record_abort(attempt_epoch)

    def clear_preview(self, _attempt_epoch: int) -> None:
        return None

    def publish_preview(self, _attempt_epoch: int, _delta: str) -> None:
        return None

    def preserve_draft(self, **_kwargs: Any) -> None:
        return None

    def promote(self, **_kwargs: Any) -> None:
        return None

    def classify_spoken_command(self, _transcript: str) -> bool:
        return False

    def handle_spoken_command(self, **_kwargs: Any) -> None:
        return None

    def rebuild_audio(self, _old: int, _epoch: int) -> None:
        return None

    def voice_dispatch_quarantined(self) -> bool:
        return False

    async def drain_capture_through(self, boundary_ns: int) -> DrainReceipt:
        return DrainReceipt(boundary_ns + 1, 0, 0, 0, 0)

    async def seal_transcript_through(
        self,
        _sequence: int,
    ) -> TranscriptRevision:
        raise AssertionError("promotion is outside these latency boundaries")

    def submit_accepted_voice_turn(self, *_args: Any) -> None:
        return None

    async def next_dispatch(self, *, timeout: float = _TRIAL_TIMEOUT_S) -> tuple[int, int, str]:
        return await asyncio.wait_for(self._dispatch_queue.get(), timeout=timeout)

    async def next_abort(self, *, timeout: float = _TRIAL_TIMEOUT_S) -> tuple[int, int]:
        return await asyncio.wait_for(self._abort_queue.get(), timeout=timeout)

    def close(self) -> None:
        for handle in self._pending_timers:
            handle.cancel()
        self._pending_timers.clear()


def _speech(sequence: int, ended_ns: int) -> AdmittedSpeechFrame:
    started_ns = max(0, ended_ns - 10_000_000)
    if ended_ns <= started_ns:
        ended_ns = started_ns + 1
    return AdmittedSpeechFrame(
        sequence,
        started_ns,
        ended_ns,
        0,
    )


def _revision(
    turn_id: str,
    revision_id: int,
    text: str,
    covered_through_ns: int,
) -> TranscriptRevision:
    return TranscriptRevision(
        turn_id=turn_id,
        revision_id=revision_id,
        stable_text="",
        revisable_text=text,
        covered_through_ns=covered_through_ns,
        mode="live",
    )


def _percentile(samples: list[float], percentile: float) -> float:
    ordered = sorted(samples)
    return ordered[max(0, math.ceil(len(ordered) * percentile) - 1)]


def _summary(samples: list[float]) -> dict[str, object]:
    rounded_samples = [round(sample, 6) for sample in samples]
    return {
        "samples_ms": rounded_samples,
        "median_ms": round(statistics.median(rounded_samples), 6),
        "p95_ms": round(_percentile(rounded_samples, 0.95), 6),
    }


async def _one_trial(
    *,
    stagger_ms: float = 0.0,
    response_eagerness_ms: int = _DEFAULT_EAGERNESS_MS,
    dispatch_delay_ms: float = 0.0,
    abort_delay_ms: float = 0.0,
    playback_delay_ms: float = 0.0,
    emit_playback: bool = True,
) -> tuple[float, float, float, float]:
    if stagger_ms > 0.0:
        await asyncio.sleep(stagger_ms / 1_000.0)

    scheduler = _PerfCounterScheduler()
    effects = _Effects(
        dispatch_delay_ms=dispatch_delay_ms,
        abort_delay_ms=abort_delay_ms,
    )
    coordinator = SpeculativeTurnCoordinator(
        effects=effects,
        scheduler=scheduler,
        response_eagerness_ms=response_eagerness_ms,
        initial_duplex_mode=DuplexMode.FULL_DUPLEX,
    )
    await coordinator.start()
    try:
        first_eos_ns = time.perf_counter_ns()
        await coordinator.submit(_speech(0, first_eos_ns))
        turn_id = coordinator.snapshot.turn_id
        if turn_id is None:
            raise RuntimeError("latency trial did not create a logical turn")
        await coordinator.submit(_revision(turn_id, 1, "first", first_eos_ns))

        first_dispatch_ns, first_epoch, _text = await effects.next_dispatch()

        await coordinator.submit(AttemptOutputDelta(first_epoch, "Ready!"))
        if playback_delay_ms > 0.0:
            await asyncio.sleep(playback_delay_ms / 1_000.0)
        if emit_playback:
            await coordinator.submit(AttemptPlaybackStarted(first_epoch))
            await coordinator.flush()

        if coordinator.snapshot.state is not SpeculativeVoiceState.SPEAKING:
            raise RuntimeError(
                "latency trial did not enter speaking playback state"
            )
        first_audio_ns = time.perf_counter_ns()

        added_eos_ns = time.perf_counter_ns()
        await coordinator.submit(_speech(1, added_eos_ns))
        audible_stop_ns, _aborted_epoch = await effects.next_abort()
        await coordinator.submit(
            _revision(turn_id, 2, "first additional", added_eos_ns)
        )

        replacement_dispatch_ns, replacement_epoch, replacement = (
            await effects.next_dispatch()
        )
        if replacement_epoch == first_epoch or replacement != "first additional":
            raise RuntimeError("latency trial did not replace the stale attempt")

        return (
            (first_dispatch_ns - first_eos_ns) / 1_000_000,
            (audible_stop_ns - added_eos_ns) / 1_000_000,
            (replacement_dispatch_ns - added_eos_ns) / 1_000_000,
            (first_audio_ns - first_eos_ns) / 1_000_000,
        )
    finally:
        effects.close()
        await coordinator.close()


async def measure_speculative_voice_latency(
    *,
    trials: int = LATENCY_TRIALS,
    response_eagerness_ms: int = _DEFAULT_EAGERNESS_MS,
    dispatch_delay_ms: float = 0.0,
    abort_delay_ms: float = 0.0,
    playback_delay_ms: float = 0.0,
    emit_playback: bool = True,
) -> dict[str, object]:
    """Measure real wall-clock coordinator latency at declared clock boundaries."""

    if type(trials) is not int or trials < 1:
        raise ValueError("latency trials must be a positive integer")
    samples = list(
        await asyncio.gather(
            *(
                _one_trial(
                    stagger_ms=index * 1.5,
                    response_eagerness_ms=response_eagerness_ms,
                    dispatch_delay_ms=dispatch_delay_ms,
                    abort_delay_ms=abort_delay_ms,
                    playback_delay_ms=playback_delay_ms,
                    emit_playback=emit_playback,
                )
                for index in range(trials)
            )
        )
    )
    dispatch = _summary([sample[0] for sample in samples])
    audible_stop = _summary([sample[1] for sample in samples])
    replacement = _summary([sample[2] for sample in samples])
    first_audio = _summary([sample[3] for sample in samples])
    thresholds = {
        "eos_to_dispatch_p95_ms_max": 850.0,
        "barge_to_audible_stop_p95_ms_max": 150.0,
        "added_eos_to_replacement_dispatch_p95_ms_max": 850.0,
        "eos_to_first_assistant_audio_median_ms_max": 1_500.0,
        "eos_to_first_assistant_audio_p95_ms_max": 2_500.0,
    }
    passed = bool(
        dispatch["p95_ms"] <= thresholds["eos_to_dispatch_p95_ms_max"]
        and audible_stop["p95_ms"] <= thresholds["barge_to_audible_stop_p95_ms_max"]
        and replacement["p95_ms"]
        <= thresholds["added_eos_to_replacement_dispatch_p95_ms_max"]
        and first_audio["median_ms"]
        <= thresholds["eos_to_first_assistant_audio_median_ms_max"]
        and first_audio["p95_ms"]
        <= thresholds["eos_to_first_assistant_audio_p95_ms_max"]
    )
    return {
        "trial_count": trials,
        "clock_boundaries": {
            "eos": "post_aec_admitted_speech_end",
            "dispatch": "attempt_dispatch_handoff",
            "audible_stop": "transport_abort_fence",
            "first_assistant_audio": "transport_playback_started",
        },
        "thresholds": thresholds,
        "eos_to_dispatch": dispatch,
        "barge_to_audible_stop": audible_stop,
        "added_eos_to_replacement_dispatch": replacement,
        "eos_to_first_assistant_audio": first_audio,
        "passed": passed,
    }


def run_speculative_voice_latency_gate(
    *,
    trials: int = LATENCY_TRIALS,
) -> dict[str, object]:
    """Run the wall-clock latency gate outside an event loop."""

    return asyncio.run(measure_speculative_voice_latency(trials=trials))


__all__ = [
    "LATENCY_TRIALS",
    "measure_speculative_voice_latency",
    "run_speculative_voice_latency_gate",
]
