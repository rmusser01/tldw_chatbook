import asyncio
from dataclasses import replace

import pytest

from Tests.Research_Workspace.test_studio_models import LOCAL, ROUTE, SECOND, SOURCE
from tldw_chatbook.Research_Workspace.egress_consent import ResearchEgressConsentService
from tldw_chatbook.Research_Workspace.studio_generation import (
    ResearchStudioGenerator,
    StudioEvidence,
    StudioRetryUnavailable,
)
from tldw_chatbook.Research_Workspace.studio_models import (
    ResearchGenerationConfig,
    ResearchStudioRequest,
    StudioSpeechChoice,
    WorkspaceOutputRef,
)
from tldw_chatbook.Research_Workspace.studio_provenance import sources_changed
from tldw_chatbook.Research_Workspace.studio_service import ResearchStudioService

pytestmark = pytest.mark.asyncio


def request(kind="report", route=ROUTE):
    return ResearchStudioRequest(
        "output-1",
        LOCAL,
        kind,
        (SOURCE, SECOND),
        ResearchGenerationConfig(title="Observatory results", item_count=2),
        route,
        7,
    )


class _GenerationFixture:
    def __init__(self):
        self.sources = (SOURCE, SECOND)
        self.approved = ()
        self.prompts = []
        self.answer = "North station results [S1]."
        self.calls = []
        self.evidence = (
            StudioEvidence(SOURCE, "Observation", "North station evidence"),
            StudioEvidence(
                replace(SECOND, source_id="other", catalog_item_id="999"),
                "Wrong item",
                "Excluded source evidence",
            ),
        )

    async def current_sources(self, ref):
        assert ref == LOCAL
        return self.sources

    async def read_evidence(self, requested):
        self.calls.append(requested.operation_id)
        return self.evidence

    async def approvals(self, ref):
        assert ref == LOCAL
        return self.approved

    async def stream(self, requested, messages):
        self.prompts.append(messages)
        yield self.answer

    def generator(self):
        return ResearchStudioGenerator(
            self.current_sources, self.read_evidence, self.stream, self.approvals
        )


async def test_studio_only_passes_captured_ready_evidence_to_the_provider():
    fixture = _GenerationFixture()
    chunks = []
    output = await fixture.generator().generate(
        request(), on_chunk=chunks.append, cancel_event=asyncio.Event()
    )
    assert output.status == "complete"
    assert output.text == fixture.answer == "".join(chunks)
    assert [row["role"] for row in fixture.prompts[0]] == ["system", "user"]
    assert "North station evidence" in repr(fixture.prompts)
    assert "Excluded source evidence" not in repr(fixture.prompts)
    assert [(citation.marker, citation.source) for citation in output.citations] == [
        ("S1", SOURCE)
    ]


@pytest.mark.parametrize(
    ("answer", "status"),
    [("North station results [S1].", "complete"), ("No source is cited.", "failed")],
)
async def test_audio_summary_returns_a_cited_script(answer, status):
    fixture = _GenerationFixture()
    fixture.answer = answer
    choice = StudioSpeechChoice("fixture", "voice-model", "reader", "wav")
    output = await fixture.generator().generate(
        replace(
            request(),
            output_kind="audio_summary",
            generation=ResearchGenerationConfig(speech=choice),
        ),
        on_chunk=lambda _: None,
        cancel_event=asyncio.Event(),
    )
    assert output.status == status
    if status == "complete":
        assert output.text == answer
        assert [citation.marker for citation in output.citations] == ["S1"]
    else:
        assert "Audio Summary" in output.failure_reason


async def test_remote_studio_requires_route_consent_and_refuses_changed_source_versions():
    fixture = _GenerationFixture()
    remote = replace(
        ROUTE,
        remote=True,
        endpoint_class="public_network",
        endpoint_fingerprint="a" * 64,
    )
    operation = request(route=remote)
    generator = fixture.generator()
    with pytest.raises(ValueError, match="consent"):
        await generator.generate(
            operation, on_chunk=lambda _: None, cancel_event=asyncio.Event()
        )
    assert not fixture.calls
    consent = ResearchEgressConsentService().preflight(operation)
    fixture.approved = (consent.fingerprint,)
    fixture.sources = (replace(SOURCE, catalog_item_version=12), SECOND)
    with pytest.raises(ValueError, match="sources changed"):
        await generator.generate(
            operation, on_chunk=lambda _: None, cancel_event=asyncio.Event()
        )
    assert not fixture.prompts


async def test_cancel_and_invalid_structured_output_do_not_return_saveable_work():
    fixture = _GenerationFixture()
    generator = fixture.generator()
    stop = asyncio.Event()
    stop.set()
    cancelled = await generator.generate(
        request(), on_chunk=lambda _: None, cancel_event=stop
    )
    assert cancelled.status == "cancelled" and not cancelled.text
    assert not fixture.calls

    fixture.answer = '{"items":[{"question":"Where?","options":["North","South"],"correct_index":8}]}'
    invalid = await generator.generate(
        request("quiz"), on_chunk=lambda _: None, cancel_event=asyncio.Event()
    )
    assert invalid.status == "failed" and not invalid.questions and not invalid.text
    fixture.answer = (
        '{"items":[{"front":"Location?","back":"North station","citations":["S1"]}]}'
    )
    valid = await generator.generate(
        request("flashcards"), on_chunk=lambda _: None, cancel_event=asyncio.Event()
    )
    assert valid.status == "complete"
    assert [card.front for card in valid.cards] == ["Location?"]
    assert valid.citations[0].source == SOURCE


async def test_retry_reuses_generated_content_after_a_canonical_write_failure():
    fixture = _GenerationFixture()
    operation = request()
    bodies = []

    class Owner:
        async def save(self, requested, generated, **_target):
            bodies.append(generated.text)
            if len(bodies) == 1:
                raise OSError("canonical owner temporarily unavailable")
            return WorkspaceOutputRef(
                LOCAL,
                requested.output_kind,
                "local_chatbook",
                "created-id",
                1,
                requested.source_snapshot,
                requested.generation.fingerprint,
                "complete",
            )

    service = ResearchStudioService(fixture.generator(), Owner())
    with pytest.raises(OSError):
        await service.generate(operation, lambda _chunk: None, asyncio.Event())
    result = await service.retry(LOCAL, operation.operation_id)
    assert result.owner_id == "created-id"
    assert bodies == [fixture.answer, fixture.answer]
    assert len(fixture.prompts) == 1


@pytest.mark.parametrize(
    ("kind", "answer"),
    [
        ("flashcards", '{"items":[{"front":"Where?","back":"North","citations":["S1"]}]}'),
        (
            "quiz",
            '{"items":[{"question":"Where?","options":["North","South"],'
            '"correct_index":0,"citations":["S1"]}]}',
        ),
    ],
)
async def test_study_items_drop_markers_when_citations_are_off(kind, answer):
    fixture = _GenerationFixture()
    fixture.answer = answer
    operation = request(kind)
    settings = replace(operation.generation.retrieval, citations=False)
    output = await fixture.generator().generate(
        replace(operation, generation=replace(operation.generation, retrieval=settings)),
        on_chunk=lambda _: None,
        cancel_event=asyncio.Event(),
    )
    assert output.status == "complete" and not output.citations
    assert [item.citations for item in (*output.cards, *output.questions)] == [()]
    assert "citations" not in repr(fixture.prompts)


class _Owner:
    def __init__(self):
        self.requests = []
        self.outputs = []

    async def save(self, requested, generated, **_target):
        self.requests.append(requested)
        self.outputs.append(generated)
        return WorkspaceOutputRef(
            LOCAL,
            requested.output_kind,
            "local_audio"
            if requested.output_kind == "audio_summary"
            else "local_chatbook",
            f"owner-{len(self.outputs)}",
            1,
            requested.source_snapshot,
            requested.generation.fingerprint,
            generated.status,
        )


@pytest.mark.parametrize(
    ("kind", "answer"),
    [
        ("report", "North station results [S1]."),
        ("research_proposal_pack", None),
        ("audio_summary", "North station results [S1]."),
    ],
)
async def test_a_finished_result_survives_a_source_change_during_the_answer(
    kind, answer
):
    from tldw_chatbook.Research_Workspace.work_product_templates import (
        TEXT_WORK_PRODUCT_TEMPLATES,
    )

    fixture = _GenerationFixture()
    operation = replace(
        request(),
        output_kind=kind,
        generation=ResearchGenerationConfig(
            speech=StudioSpeechChoice("fixture", "voice-model", "reader", "wav")
        )
        if kind == "audio_summary"
        else request().generation,
    )
    if answer is None:
        fixture.evidence = tuple(
            StudioEvidence(source, "Observation", "North station evidence")
            for source in (SOURCE, SECOND)
        )
        template = TEXT_WORK_PRODUCT_TEMPLATES[operation.output_kind]
        answer = "\n\n".join(
            f"## {heading}\nNorth station results [S1]."
            for heading in template.sections
        )

    async def stream(_requested, _messages):
        yield answer
        fixture.sources = (replace(SOURCE, catalog_item_version=12),)

    fixture.stream = stream
    output = await fixture.generator().generate(
        operation, on_chunk=lambda _: None, cancel_event=asyncio.Event()
    )
    assert output.status == "complete" and "North station" in output.text


async def test_ready_modes_and_unselected_companions_do_not_count_as_a_change():
    fixture = _GenerationFixture()
    # Vector indexing finished after the sources were captured.
    fixture.sources = tuple(
        replace(source, ready_modes=("fts", "semantic")) for source in fixture.sources
    )
    output = await fixture.generator().generate(
        request(), on_chunk=lambda _: None, cancel_event=asyncio.Event()
    )
    assert output.status == "complete"


async def test_provenance_records_only_the_sources_that_were_read():
    owner = _Owner()
    fixture = _GenerationFixture()
    studio = ResearchStudioService(fixture.generator(), owner)
    turn = request()
    saved = await studio.generate(turn, lambda _: None, asyncio.Event())
    assert turn.source_snapshot == (SOURCE, SECOND)
    assert owner.requests[0].source_snapshot == saved.source_snapshot == (SOURCE,)


@pytest.mark.parametrize(
    ("kind", "answer", "status"),
    [
        ("report", "North station results [S1].", "complete"),
        ("quiz", '{"items":[{"question":"Whe', "failed"),
    ],
)
async def test_an_answer_cut_at_the_token_limit_says_so(kind, answer, status):
    from tldw_chatbook.tldw_api.chat_completion_client import STREAM_TRUNCATED

    fixture = _GenerationFixture()

    async def stream(_requested, _messages):
        yield answer
        yield STREAM_TRUNCATED

    fixture.stream = stream
    studio = ResearchStudioService(fixture.generator(), _Owner())
    turn = request(kind)
    output = await studio.generator.generate(
        turn, on_chunk=lambda _: None, cancel_event=asyncio.Event()
    )
    assert output.status == status
    if status == "complete":
        assert output.truncated and "Max output tokens" in output.text
    else:
        assert "Raise the limit" in output.failure_reason


_CARD = '{"front":"Where?","back":"North","citations":["S1"]}'


@pytest.mark.parametrize(
    "answer",
    [
        '```\n{"items":[%s]}\n```' % _CARD,
        '```JSON\n{"items":[%s]}\n```' % _CARD,
        '{"title":"Cards","items":[%s]}' % _CARD,
        '{"items":[%s]}' % ",".join([_CARD] * 5),
    ],
    ids=["plain-fence", "upper-fence", "extra-key", "extra-items"],
)
async def test_harmless_study_reply_differences_keep_the_paid_items(answer):
    fixture = _GenerationFixture()
    fixture.answer = answer
    output = await fixture.generator().generate(
        request("flashcards"), on_chunk=lambda _: None, cancel_event=asyncio.Event()
    )
    assert output.status == "complete"
    assert 1 <= len(output.cards) <= request().generation.item_count


async def test_a_model_label_provenance_cannot_hold_is_refused_before_the_provider_call():
    fixture = _GenerationFixture()
    owner = _Owner()
    studio = ResearchStudioService(fixture.generator(), owner)
    # The route accepts this name. The saved provenance reads "sk-" as a secret.
    turn = request(route=replace(ROUTE, model="vendor/sk-large"))
    with pytest.raises(ValueError, match="provenance"):
        await studio.generate(turn, lambda _: None, asyncio.Event())
    assert not fixture.prompts and not owner.outputs


async def test_a_pending_retry_outlives_the_service_that_started_it():
    attempts = {}
    turn = request()

    class Offline:
        async def save(self, *_args, **_target):
            raise OSError("canonical owner temporarily unavailable")

    first = _GenerationFixture()
    studio = ResearchStudioService(first.generator(), Offline(), attempts=attempts)
    with pytest.raises(OSError):
        await studio.generate(turn, lambda _: None, asyncio.Event())
    assert [row.unsaved_result for row in attempts.values()] == [True]

    # A new screen builds new adapters.
    second = _GenerationFixture()
    reopened = ResearchStudioService(second.generator(), _Owner(), attempts=attempts)
    pending = reopened.pending(LOCAL)
    assert pending.request == turn
    saved = await reopened.generate(pending.request, lambda _: None, asyncio.Event())
    assert saved.status == "complete" and not second.prompts
    assert reopened.pending(LOCAL) is None
    assert [row.unsaved_result for row in attempts.values()] == [False]
    assert reopened.options_for(saved) == turn.generation


async def test_an_item_its_owner_created_is_linked_when_stop_arrives_late():
    fixture = _GenerationFixture()
    stop = asyncio.Event()

    class Speech(_Owner):
        async def prepare_output(self, _requested, generated, *, cancel_event):
            stop.set()
            return replace(generated, native_owner=("8", 1))

    owner = Speech()
    choice = StudioSpeechChoice("fixture", "voice-model", "reader", "wav")
    turn = replace(
        request(),
        output_kind="audio_summary",
        generation=ResearchGenerationConfig(speech=choice),
    )
    await ResearchStudioService(fixture.generator(), owner).generate(
        turn, lambda _: None, stop
    )
    assert [row.native_owner for row in owner.outputs] == [("8", 1)]


async def test_an_unsaved_result_outlives_later_runs_and_the_limit():
    class Offline(_Owner):
        async def save(self, requested, generated, **target):
            if requested.operation_id == "output-1":
                raise OSError("canonical owner temporarily unavailable")
            return await super().save(requested, generated, **target)

    attempts = {}
    studio = ResearchStudioService(
        _GenerationFixture().generator(), Offline(), attempts=attempts
    )
    turn = request()
    with pytest.raises(OSError):
        await studio.generate(turn, lambda _: None, asyncio.Event())
    for number in range(2, 40):
        later = replace(turn, operation_id=f"output-{number}")
        await studio.generate(later, lambda _: None, asyncio.Event())
    assert len(attempts) == 32
    assert studio.pending(LOCAL).request == turn


async def test_changed_sources_end_retry_but_a_selection_change_does_not():
    fixture = _GenerationFixture()
    studio = ResearchStudioService(fixture.generator(), _Owner())
    turn = replace(
        request(),
        source_snapshot=tuple(
            replace(source, association_version=1) for source in fixture.sources
        ),
    )
    fixture.evidence = (
        StudioEvidence(turn.source_snapshot[0], "Observation", "Station evidence"),
    )
    # A Server raises this version of every source when any checkbox changes.
    fixture.sources = tuple(
        replace(source, association_version=4) for source in turn.source_snapshot
    )
    saved = await studio.generate(turn, lambda _: None, asyncio.Event())
    assert saved.status == "complete"
    current = {source.source_id: source for source in fixture.sources}
    assert not sources_changed(saved, current)

    changed = replace(fixture.sources[0], catalog_item_version=12)
    assert sources_changed(saved, {**current, changed.source_id: changed})
    fixture.sources = (changed, fixture.sources[1])
    with pytest.raises(StudioRetryUnavailable, match="Start a new generation"):
        await studio.generate(
            replace(turn, operation_id="output-2"), lambda _: None, asyncio.Event()
        )
    assert studio.pending(LOCAL) is None
