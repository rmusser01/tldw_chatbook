"""Native completed owners use the actual common wire budget."""

from dataclasses import replace

from Tests.Chat.test_reasoning_prefill_tool_replay import _checkpoint
from tldw_chatbook.Chat.console_prepared_request import (
    CONTINUATION_OWNER_KEY,
    build_console_request,
    prepare_provider_request,
    resolve_request_capacity,
    thaw_json,
)
from tldw_chatbook.Chat.provider_continuation import (
    ContinuationOwnerGroup,
    ContinuationResult,
)


def test_completed_tool_reasoning_is_counted_once_in_prepared_wire():
    checkpoint = _checkpoint()
    round_ = checkpoint.rounds[0]
    call = replace(round_.calls[0], state="completed", result=ContinuationResult("2"))
    checkpoint = replace(checkpoint, rounds=(replace(round_, calls=(call,)),))
    group = ContinuationOwnerGroup("owner", checkpoint, checkpoint.rounds)
    rows = [
        {"role": "user", "content": "Solve"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
            ],
            CONTINUATION_OWNER_KEY: "owner",
        },
        {"role": "tool", "tool_call_id": call.call_id, "content": "2"},
    ]
    counted = []

    def counter(messages, model):
        counted.append(messages)
        return sum(
            len(str(row.get("content", "")))
            + len(str(row.get("reasoning_content", "")))
            for row in messages
        )

    prepared = prepare_provider_request(
        build_console_request(rows, continuation_groups=(group,)),
        provider="llama_cpp",
        wire_style="distinct_roles",
        model="model",
        capacity=resolve_request_capacity(
            context_window_tokens=10000, requested_response_tokens=100
        ),
        count_fn=counter,
    )
    wire = [thaw_json(row) for row in prepared.messages]
    assert wire[1]["reasoning_content"] == " \tSeed generated"
    assert prepared.accounting.total_input_tokens == counter(wire, "model")


def _complete_group(owner="owner", *, provider="llama_cpp", answer="answer"):
    from tldw_chatbook.Chat.provider_continuation import ContinuationRound

    checkpoint = _checkpoint()
    round_ = checkpoint.rounds[0]
    call = replace(round_.calls[0], state="completed", result=ContinuationResult("2"))
    rounds = (replace(round_, calls=(call,)),)
    if provider == "llama_cpp":
        rounds += (
            ContinuationRound(
                assistant_content=answer, reasoning_blocks=("final thought",), calls=()
            ),
        )
    checkpoint = replace(
        checkpoint,
        provider=provider,
        schema_version=checkpoint.schema_version if provider == "llama_cpp" else 1,
        native_target=checkpoint.native_target if provider == "llama_cpp" else None,
        state="complete",
        rounds=rounds,
    )
    return ContinuationOwnerGroup(owner, checkpoint, checkpoint.rounds)


def test_historical_visible_only_expansion_emits_local_final_once_and_preserves_deepseek_final():
    from tldw_chatbook.Chat.console_prepared_request import _project_continuation_unit

    for provider in ("llama_cpp", "deepseek"):
        group = _complete_group(provider=provider)
        rows, origins, owners = _project_continuation_unit(
            [
                {
                    "role": "assistant",
                    "content": "answer",
                    CONTINUATION_OWNER_KEY: "owner",
                }
            ],
            (group,),
        )
        assert [row["content"] for row in rows] == ["", "2", "answer"]
        assert rows[0]["reasoning_content"] == " \tSeed generated"
        assert origins == [((0,), "owner")] * 3
        assert owners == {"owner"}


def test_unrelated_owners_reusing_tool_ids_never_cross_bind():
    from tldw_chatbook.Chat.console_prepared_request import _project_continuation_unit

    groups = (_complete_group("a"), _complete_group("b", answer="other"))
    source = [
        {
            "role": "assistant",
            "content": group.checkpoint.rounds[-1].assistant_content,
            CONTINUATION_OWNER_KEY: group.owner_message_id,
        }
        for group in groups
    ]
    rows, origins, owners = _project_continuation_unit(source, groups)
    assert [row["content"] for row in rows] == ["", "2", "answer", "", "2", "other"]
    assert origins == [((0,), "a")] * 3 + [((1,), "b")] * 3
    assert owners == {"a", "b"}


import pytest


@pytest.mark.parametrize("capture", [False, True])
def test_required_projection_composes_exact_runtime_guidance_sources(capture):
    from tldw_chatbook.Chat.console_trace_models import FrozenTracePolicy, new_opaque_id
    from tldw_chatbook.Chat.console_trace_provenance import (
        ConsoleTraceCaptureMode,
        SavedRevisionTraceProvenance,
        TraceTransformKind,
    )
    from tldw_chatbook.Chat.local_reasoning import (
        EXCHANGE_CONTINUATION_KEY,
        ReasoningReplayPolicy,
    )

    group = _complete_group(provider="deepseek")
    group = replace(group, checkpoint=replace(group.checkpoint, state="active"))
    call = group.rounds[0].calls[0]
    rows = [
        {"role": "user", "content": "Solve"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
            ],
            CONTINUATION_OWNER_KEY: "owner",
        },
        {"role": "tool", "tool_call_id": call.call_id, "content": "2"},
        {"role": "user", "content": "keep going", EXCHANGE_CONTINUATION_KEY: True},
    ]
    revisions = tuple(SavedRevisionTraceProvenance(new_opaque_id()) for row in rows)
    capture_mode = (
        ConsoleTraceCaptureMode.CAPTURE_ON
        if capture
        else ConsoleTraceCaptureMode.CAPTURE_OFF
    )
    kwargs = (
        {
            "message_provenance": revisions,
            "memory_provenance": (),
            "mandatory_provenance": (),
            "tool_provenance": (),
            "capture_policy": FrozenTracePolicy(new_opaque_id(), "v1", False, None),
        }
        if capture
        else {}
    )
    semantic = build_console_request(
        rows, continuation_groups=(group,), capture_mode=capture_mode, **kwargs
    )
    counter = lambda rows, model: len(str(rows))
    prepared = prepare_provider_request(
        semantic,
        provider="llama_cpp",
        wire_style="distinct_roles",
        model="model",
        capacity=resolve_request_capacity(context_window_tokens=None),
        reasoning_replay=ReasoningReplayPolicy("current", "test", "Gemma 4"),
        count_fn=counter,
    )
    wire = [thaw_json(row) for row in prepared.messages]
    assert wire[1]["reasoning_content"] == " \tSeed generated"
    assert wire[-1]["content"] == "2\n\n[Runtime guidance]\nkeep going"
    assert len(wire) == 3
    assert prepared.accounting.total_input_tokens == counter(wire, "model")
    if capture:
        projected = prepared.provenance.messages
        assert projected[1].inputs == (
            revisions[1],
            semantic.provenance.active_continuations[0],
        )
        assert projected[-1].transform is TraceTransformKind.RUNTIME_GUIDANCE
        assert projected[-1].inputs == (revisions[2], revisions[3])


def test_native_whole_owner_eviction_recounts_only_remaining_projected_wire():
    groups = (_complete_group("a"), _complete_group("b", answer="other"))
    semantic = build_console_request(
        [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "answer", CONTINUATION_OWNER_KEY: "a"},
            {"role": "user", "content": "new"},
            {"role": "assistant", "content": "other", CONTINUATION_OWNER_KEY: "b"},
            {"role": "user", "content": "current"},
        ],
        continuation_groups=groups,
    )
    counter = lambda rows, model: sum(
        len(str(row.get("content", ""))) + len(str(row.get("reasoning_content", "")))
        for row in rows
    )

    def prepare(request, ceiling=None):
        return prepare_provider_request(
            request,
            provider="llama_cpp",
            wire_style="distinct_roles",
            model="model",
            count_fn=counter,
            capacity=resolve_request_capacity(
                context_window_tokens=None if ceiling is None else ceiling + 522,
                requested_response_tokens=10,
            ),
        )

    selected = prepare(semantic.without_oldest_units(1))
    result = prepare(semantic, selected.accounting.total_input_tokens)
    assert result.dropped_units == 1
    assert [group.owner_message_id for group in result.continuation_groups] == ["b"]
    wire = [thaw_json(row) for row in result.messages]
    assert len([row for row in wire if "reasoning_content" in row]) == 2
    assert result.accounting.total_input_tokens == counter(wire, "model")


@pytest.mark.parametrize("invalid", ["wrong-owner", "wrong-artifact", "extra-sidecar"])
def test_continuation_replay_provenance_refuses_unrelated_causes(invalid):
    from tldw_chatbook.Chat.console_trace_models import FrozenTracePolicy, new_opaque_id
    from tldw_chatbook.Chat.console_trace_provenance import (
        DerivedTraceProvenance,
        ProviderArtifactTraceProvenance,
        SavedRevisionTraceProvenance,
        TraceProvenanceAlignmentError,
        TraceProvenanceSource,
        TraceTransformKind,
    )

    policy = FrozenTracePolicy(new_opaque_id(), "v1", False, None)
    owner = SavedRevisionTraceProvenance(new_opaque_id())
    other = SavedRevisionTraceProvenance(new_opaque_id())
    artifact = ProviderArtifactTraceProvenance(
        TraceProvenanceSource.CONTINUATION, policy
    )
    attachment = DerivedTraceProvenance(
        TraceTransformKind.CONTINUATION_ATTACHMENT, (owner,), artifact=artifact
    )
    inputs = (other if invalid == "wrong-owner" else owner, attachment)
    if invalid == "extra-sidecar":
        inputs += (attachment,)
    if invalid == "wrong-artifact":
        artifact = ProviderArtifactTraceProvenance(
            TraceProvenanceSource.THINKING, policy
        )
    with pytest.raises(TraceProvenanceAlignmentError):
        DerivedTraceProvenance(
            TraceTransformKind.CONTINUATION_REPLAY, inputs, artifact=artifact
        )


@pytest.mark.parametrize("omitted", [True, False])
def test_continuation_replay_cannot_promote_private_source_to_artifact(omitted):
    from tldw_chatbook.Chat.console_trace_models import FrozenTracePolicy, new_opaque_id
    from tldw_chatbook.Chat.console_trace_provenance import (
        DerivedTraceProvenance,
        OmittedTraceProvenance,
        ProviderArtifactTraceProvenance,
        TraceOmissionReason,
        TraceProvenanceAlignmentError,
        TraceProvenanceSource,
        TraceTransformKind,
    )

    policy = FrozenTracePolicy(new_opaque_id(), "v1", False, None)
    source = (
        OmittedTraceProvenance(
            TraceProvenanceSource.TOOL_CALL, TraceOmissionReason.SOURCE_UNAVAILABLE
        )
        if omitted
        else ProviderArtifactTraceProvenance(
            TraceProvenanceSource.PROJECT_INSTRUCTION, policy
        )
    )
    artifact = ProviderArtifactTraceProvenance(
        TraceProvenanceSource.CONTINUATION, policy
    )
    attachment = DerivedTraceProvenance(
        TraceTransformKind.CONTINUATION_ATTACHMENT, (source,), artifact=artifact
    )
    with pytest.raises(TraceProvenanceAlignmentError):
        DerivedTraceProvenance(
            TraceTransformKind.CONTINUATION_REPLAY,
            (source, attachment),
            artifact=artifact,
        )


def test_active_visible_only_owner_refuses_partial_preparation_without_private_error():
    checkpoint = _checkpoint()
    group = ContinuationOwnerGroup("owner", checkpoint, checkpoint.rounds)
    semantic = build_console_request(
        [
            {"role": "user", "content": "Solve"},
            {"role": "assistant", "content": "", CONTINUATION_OWNER_KEY: "owner"},
        ],
        continuation_groups=(group,),
    )
    with pytest.raises(ValueError) as exc:
        prepare_provider_request(
            semantic,
            provider="llama_cpp",
            wire_style="distinct_roles",
            model="model",
            capacity=resolve_request_capacity(context_window_tokens=None),
        )
    assert "Seed" not in str(exc.value)


def test_tagged_owner_cannot_borrow_a_later_unrelated_checkpoint_round():
    from tldw_chatbook.Chat.provider_continuation import continuation_round_messages

    checkpoint = _checkpoint()
    round_ = checkpoint.rounds[0]
    call = replace(round_.calls[0], state="completed", result=ContinuationResult("2"))
    rounds = (replace(round_, calls=(call,)),)
    checkpoint = replace(checkpoint, rounds=rounds)
    actual = continuation_round_messages(rounds, require_results=True)
    unrelated = continuation_round_messages(
        (replace(rounds[0], calls=(replace(call, call_id="unrelated-call"),)),),
        require_results=True,
    )
    unrelated[0][CONTINUATION_OWNER_KEY] = "owner"
    semantic = build_console_request(
        [{"role": "user", "content": "Solve"}, *unrelated, *actual],
        continuation_groups=(ContinuationOwnerGroup("owner", checkpoint, rounds),),
    )
    with pytest.raises(ValueError) as exc:
        prepare_provider_request(
            semantic,
            provider="llama_cpp",
            wire_style="distinct_roles",
            model="model",
            capacity=resolve_request_capacity(context_window_tokens=None),
        )
    assert "Seed" not in str(exc.value)


@pytest.mark.parametrize("extra_unrelated_round", [False, True])
def test_exact_multiround_owner_preserves_order_and_source_provenance(
    extra_unrelated_round,
):
    from tldw_chatbook.Chat.console_trace_models import FrozenTracePolicy, new_opaque_id
    from tldw_chatbook.Chat.console_trace_provenance import (
        ConsoleTraceCaptureMode,
        SavedRevisionTraceProvenance,
    )
    from tldw_chatbook.Chat.provider_continuation import continuation_round_messages

    checkpoint = _checkpoint()
    first = checkpoint.rounds[0]
    first = replace(
        first,
        calls=(
            replace(first.calls[0], state="completed", result=ContinuationResult("2")),
        ),
    )
    second = replace(
        first,
        assistant_content="next",
        reasoning_blocks=("second reasoning",),
        calls=(
            replace(first.calls[0], call_id="call-2", result=ContinuationResult("3")),
        ),
    )
    checkpoint = replace(checkpoint, rounds=(first, second))
    rows = continuation_round_messages(checkpoint.rounds, require_results=True)
    for row in rows:
        row.pop("reasoning_content", None)
    rows[0][CONTINUATION_OWNER_KEY] = "owner"
    if extra_unrelated_round:
        rows[2:2] = continuation_round_messages(
            (
                replace(
                    second, calls=(replace(second.calls[0], call_id="unrelated-call"),)
                ),
            ),
            require_results=True,
        )
    revisions = tuple(SavedRevisionTraceProvenance(new_opaque_id()) for _ in rows)
    semantic = build_console_request(
        rows,
        continuation_groups=(
            ContinuationOwnerGroup("owner", checkpoint, checkpoint.rounds),
        ),
        message_provenance=revisions,
        memory_provenance=(),
        mandatory_provenance=(),
        tool_provenance=(),
        capture_policy=FrozenTracePolicy(new_opaque_id(), "v1", False, None),
        capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
    )

    def prepare():
        return prepare_provider_request(
            semantic,
            provider="llama_cpp",
            wire_style="distinct_roles",
            model="model",
            capacity=resolve_request_capacity(context_window_tokens=None),
        )

    if extra_unrelated_round:
        with pytest.raises(ValueError):
            prepare()
        return
    prepared = prepare()
    assert prepared.messages[0]["reasoning_content"] == " \tSeed generated"
    assert prepared.messages[2]["reasoning_content"] == "second reasoning"
    assert prepared.provenance.messages[2].inputs[:-1] == (revisions[0], revisions[2])
