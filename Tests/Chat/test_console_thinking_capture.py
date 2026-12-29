"""Round-owned capture of explicit provider thinking evidence."""

from __future__ import annotations

import pytest

from tldw_chatbook.Chat.console_provider_gateway import (
    ProviderProprietaryThinkingEvidence,
    ProviderThinkingCaptureError,
    ProviderThinkingDelta,
    ProviderToolCalls,
)
from tldw_chatbook.Chat.console_thinking_capture import ThinkingCapture
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    MAX_THINKING_BLOCK_ID_CHARS,
    MAX_THINKING_TEXT_BYTES,
    DisplayableThinkingBlock,
    ProprietaryThinkingBlock,
)


def _delta(text: str = "reason") -> ProviderThinkingDelta:
    return ProviderThinkingDelta(
        text=text,
        provider="llama_cpp",
        model="reasoner",
        protocol="chat_completions",
        source_format="start_anchored_think",
    )


def _proprietary() -> ProviderProprietaryThinkingEvidence:
    return ProviderProprietaryThinkingEvidence(
        provider="moonshot",
        model="kimi",
        protocol="chat_completions",
        source_format="reasoning_content",
    )


def test_multiple_deltas_form_one_round_owned_block() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")

    first = capture.observe(_delta("first "))
    second = capture.observe(_delta("second"))
    settled = capture.settle("complete")

    assert first.changed_block_id == second.changed_block_id
    assert settled.envelope is not None
    assert len(settled.envelope.blocks) == 1
    block = settled.envelope.blocks[0]
    assert isinstance(block, DisplayableThinkingBlock)
    assert block.text == "first second"
    assert block.round_ordinal == 0
    assert block.status == "complete"


def test_tool_boundary_advances_round_and_preserves_order() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")

    capture.observe(_delta("plan"))
    boundary = capture.observe(ProviderToolCalls(()))
    capture.observe(_delta("result"))
    settled = capture.settle("complete")

    assert boundary.collapse_boundary_reached is True
    assert settled.envelope is not None
    assert [block.round_ordinal for block in settled.envelope.blocks] == [0, 1]
    assert [block.text for block in settled.envelope.blocks] == ["plan", "result"]
    assert settled.envelope.blocks[0].block_id != settled.envelope.blocks[1].block_id


def test_tool_call_progress_is_activity_and_captures_nothing() -> None:
    """PR #4319 review: the direct-reply consumer passes every non-str chunk
    here, and a streaming tool call's progress item (TASK-47845) raised
    ``TypeError``. It is activity only: no block, no boundary, no envelope."""
    from tldw_chatbook.Chat.console_provider_gateway import ProviderToolCallProgress

    capture = ThinkingCapture(assistant_owner_id="assistant-1")
    capture.observe(_delta("plan"))

    update = capture.observe(ProviderToolCallProgress("fs_write", 4096, 4096))
    capture.observe(_delta(" more"))
    settled = capture.settle("complete")

    assert update.envelope is None and update.changed_block_id is None
    assert update.collapse_boundary_reached is False
    assert [block.text for block in settled.envelope.blocks] == ["plan more"]


def test_proprietary_occurrence_is_deduplicated_per_round_without_text() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")

    first = capture.observe(_proprietary())
    second = capture.observe(_proprietary())
    settled = capture.settle("complete")

    assert first.changed_block_id == second.changed_block_id
    assert settled.envelope is not None
    assert len(settled.envelope.blocks) == 1
    assert isinstance(settled.envelope.blocks[0], ProprietaryThinkingBlock)
    assert not hasattr(settled.envelope.blocks[0], "text")


def test_answer_first_records_collapse_boundary_without_fabricating_evidence() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")

    boundary = capture.observe("answer")
    settled = capture.settle("complete")

    assert boundary.collapse_boundary_reached is True
    assert boundary.changed_block_id is None
    assert settled.envelope is None


def test_answer_boundary_is_reported_only_once_per_round() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")
    capture.observe(_delta())

    first = capture.observe("first answer chunk")
    second = capture.observe("second answer chunk")
    tool = capture.observe(ProviderToolCalls(()))

    assert first.collapse_boundary_reached is True
    assert second.collapse_boundary_reached is False
    assert tool.collapse_boundary_reached is False


def test_tool_first_records_boundary_and_next_evidence_belongs_to_next_round() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")

    boundary = capture.observe(ProviderToolCalls(()))
    capture.observe(_delta())
    settled = capture.settle("complete")

    assert boundary.envelope is None
    assert boundary.collapse_boundary_reached is True
    assert settled.envelope is not None
    assert settled.envelope.blocks[0].round_ordinal == 1


def test_terminal_only_proprietary_event_is_actual_evidence() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")

    capture.observe(_proprietary())
    settled = capture.settle("complete")

    assert settled.envelope is not None
    assert settled.envelope.blocks[0].status == "complete"
    assert settled.collapse_boundary_reached is True


def test_evidence_after_answer_boundary_is_immediately_collapsed_once() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")
    capture.observe("answer")

    first = capture.observe(_proprietary())
    duplicate = capture.observe(_proprietary())
    settled = capture.settle("complete")

    assert first.collapse_boundary_reached is True
    assert duplicate.collapse_boundary_reached is False
    assert settled.collapse_boundary_reached is False


@pytest.mark.parametrize("outcome", ["stopped", "failed"])
def test_noncomplete_terminal_marks_only_open_round(outcome: str) -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")
    capture.observe(_delta("closed round"))
    capture.observe(ProviderToolCalls(()))
    capture.observe(_delta("open round"))

    settled = capture.settle(outcome)

    assert settled.envelope is not None
    assert [block.status for block in settled.envelope.blocks] == [
        "complete",
        outcome,
    ]


def test_capture_rejects_cumulative_text_overflow_without_exposing_content() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")
    capture.observe(_delta("a" * MAX_THINKING_TEXT_BYTES))

    with pytest.raises(
        ProviderThinkingCaptureError, match="Provider thinking capture failed"
    ) as error:
        capture.observe(_delta("b"))

    assert "aaaa" not in str(error.value)


def test_capture_rejects_block_overflow() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")
    for _ in range(32):
        capture.observe(_proprietary())
        capture.observe(ProviderToolCalls(()))

    with pytest.raises(
        ProviderThinkingCaptureError, match="Provider thinking capture failed"
    ):
        capture.observe(_proprietary())


def test_block_ids_are_capture_unique_bounded_and_provider_text_free() -> None:
    first = ThinkingCapture(assistant_owner_id="assistant-1")
    second = ThinkingCapture(assistant_owner_id="assistant-1")
    other = ThinkingCapture(assistant_owner_id="assistant-2")

    first_id = first.observe(_delta()).changed_block_id
    second_id = second.observe(_delta()).changed_block_id
    other_id = other.observe(_delta()).changed_block_id

    assert len({first_id, second_id, other_id}) == 3
    assert first_id is not None
    assert first_id.isascii()
    assert len(first_id) <= MAX_THINKING_BLOCK_ID_CHARS
    assert "llama_cpp" not in str(first_id)


def test_no_event_means_no_recorded_evidence() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")
    capture.observe("answer")

    assert capture.settle("complete").envelope is None


def test_text_append_deltas_skip_full_canonical_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """task-33081: per-delta work must not serialize the whole envelope.

    Each thinking delta used to run a full canonical encode/parse/encode
    round-trip of the ENTIRE accumulated envelope (and the store seam
    re-ran it), making long reasoning streams quadratic. Text-appends now
    validate incrementally; only structural changes hit the dumper.
    """
    from tldw_chatbook.Chat import console_thinking_capture

    calls = 0
    real_dump = console_thinking_capture.dump_thinking_blocks_json

    def counting_dump(envelope):
        nonlocal calls
        calls += 1
        return real_dump(envelope)

    monkeypatch.setattr(
        console_thinking_capture, "dump_thinking_blocks_json", counting_dump
    )

    capture = ThinkingCapture(assistant_owner_id="perf-owner")
    delta = _delta("x" * 64)
    capture.observe(delta)
    for _ in range(200):
        capture.observe(_delta("y" * 64))

    # One structural install (the first block); appends validated inline.
    # settle() on an already-"complete" block is not a structural change.
    assert calls == 1
    settled = capture.settle("complete")
    assert settled.envelope is not None
    assert len(settled.envelope.blocks) == 1
    assert calls == 1
    assert settled.envelope.blocks[0].text == "x" * 64 + "y" * 64 * 200


def test_text_append_caps_still_fail_capture_at_exact_limits() -> None:
    """task-33081: incremental checks preserve the canonical size caps."""
    capture = ThinkingCapture(assistant_owner_id="cap-owner")
    chunk = "z" * 4096
    capture.observe(_delta(chunk))
    # MAX_THINKING_TEXT_BYTES per block, enforced without per-delta dumps.
    with pytest.raises(ProviderThinkingCaptureError):
        for _ in range(MAX_THINKING_TEXT_BYTES // 4096 + 2):
            capture.observe(_delta(chunk))


def test_control_character_deltas_enforce_the_canonical_envelope_cap() -> None:
    """task-33081 (Qodo round): raw-byte counting let escaped control
    characters overshoot the canonical 1 MiB envelope; the exact
    canonical-contribution check must fail capture before the cap."""
    from tldw_chatbook.Provider_Contract.thinking_blocks import (
        MAX_THINKING_ENVELOPE_BYTES,
        canonical_json_text_bytes,
    )

    # A control character contributes 6 canonical bytes but 1 raw byte.
    assert canonical_json_text_bytes("\x01") == 6
    capture = ThinkingCapture(assistant_owner_id="escape-owner")
    per_delta = "\x01" * 1024
    capture.observe(_delta(per_delta))
    # Each delta adds 6 KiB canonically but only 1 KiB raw; the raw
    # per-block cap (256 KiB) must NOT be the tripwire here.
    with pytest.raises(ProviderThinkingCaptureError):
        for _ in range(MAX_THINKING_ENVELOPE_BYTES // (6 * 1024) + 2):
            capture.observe(_delta(per_delta))
    blocks = capture._blocks if capture._blocks else ()
    assert len(blocks) == 1
    assert len(blocks[0].text.encode("utf-8")) <= 256 * 1024


def test_a_block_created_after_a_restore_never_reuses_a_discarded_id() -> None:
    """TASK-42472: a failed call's block is discarded, but its id stays spent."""
    capture = ThinkingCapture(assistant_owner_id="assistant-1")
    point = capture.checkpoint()
    discarded = capture.observe(_delta("failed call")).changed_block_id

    assert capture.restore(point).envelope is None
    retried = capture.observe(_delta("retry")).changed_block_id

    assert discarded is not None and retried is not None
    assert retried != discarded
    envelope = capture.snapshot().envelope
    assert envelope is not None
    assert [block.text for block in envelope.blocks] == ["retry"]


def test_a_restore_brings_back_the_block_text_held_at_the_checkpoint() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")
    capture.observe(_delta("first "))
    point = capture.checkpoint()
    capture.observe(_delta("second"))

    restored = capture.restore(point).envelope
    assert restored is not None
    assert [block.text for block in restored.blocks] == ["first "]
    # Appending after the restore starts from the restored text.
    capture.observe(_delta("third"))
    envelope = capture.snapshot().envelope
    assert envelope is not None
    assert [block.text for block in envelope.blocks] == ["first third"]


def test_restore_after_settle_raises() -> None:
    capture = ThinkingCapture(assistant_owner_id="assistant-1")
    point = capture.checkpoint()
    capture.observe(_delta("reason"))
    capture.settle("complete")

    with pytest.raises(RuntimeError, match="already settled"):
        capture.restore(point)


@pytest.mark.parametrize("version", [1, 2])
def test_capture_response_profile_accepts_supported_thinking_readers(version):
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_trace_service import _response_projection_profile

    profile = _response_projection_profile(
        SimpleNamespace(
            thinking_stream_disposition="displayable",
            thinking_round_trip_version=version,
            execution_key="llama_cpp",
            model="reasoner",
            continuation_protocol=None,
            api_mode="chat_completions",
        )
    )
    assert profile is not None
    # Ordinary capture keeps its existing canonical projection contract.
    assert profile["thinking_round_trip_version"] == 1
