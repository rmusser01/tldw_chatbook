"""The real trace planner admits a saved Kimi chat's turn 3+ (ADR-337 amendment).

TASK-34100.3 (folding in TASK-34100.3.1), review v5r1 F3/TE-1/TE-2/TE-7.
``Tests/Chat/test_console_trace_domain_append.py`` pins the pure rule with a
stand-in ``matches``. These tests drive ``ConsoleTraceService.
prepare_current_surface_delta`` itself, with a real ChaChaNotes database and
trace repository, over the request shape a saved chat with a reasoning-replay
model sends: every saved message as its semantic revision, and every earlier
reply's reasoning checkpoint as a typed attachment to that reply's revision.
Each reply and each checkpoint is distinct, so an admission that picks,
reorders or reattaches the wrong entry cannot reconstruct the request.

Turn N's request is the recorded messages, then the previous reply and the new
user message, then the recorded checkpoints, then the previous reply's
checkpoint. Nothing recorded changes, so the planner must admit exactly the
new entries of each domain, warm (the service still holds the previous turn's
surface checkpoint) and cold (a new service rebuilds it from the ledger), and
the ledger must then read back as the request that was sent. A request whose
saved history really changed must still be refused, and the hook's scope
guards (route, live native custody, completed project-context turn) must
leave every other send on the existing rules.

The Console's own sends use the ``agent_first`` route, which needs a real
actor chain in its provenance; that route is covered end to end by
``Tests/UI/test_console_moonshot_reasoning_reply.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import asyncio
import json
from types import SimpleNamespace

import pytest

from tldw_chatbook.Chat.console_trace_final_values import (
    CompletedToolTurnWitness,
    build_verified_surface_delta,
    verify_provider_request_shadow,
)
from tldw_chatbook.Chat.console_trace_models import FrozenTracePolicy, new_opaque_id
from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
from tldw_chatbook.Chat.console_trace_provenance import (
    ConsoleRequestRoute,
    DerivedTraceProvenance,
    ProviderArtifactTraceProvenance,
    ProviderRequestProvenance,
    SavedRevisionTraceProvenance,
    TraceProvenanceSource,
    TraceTransformKind,
    request_route_provenance,
)
from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository
from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService
from tldw_chatbook.Provider_Contract.provider_continuation import (
    dump_provider_continuation_json,
    parse_provider_continuation_json,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

REFUSED = "unsupported_surface_change"


@pytest.fixture
def db(tmp_path) -> CharactersRAGDB:
    database = CharactersRAGDB(str(tmp_path / "trace.sqlite"), "task-34100-3-planner")
    yield database
    database.close_connection()


@pytest.fixture
def repository() -> ConsoleTraceRepository:
    return ConsoleTraceRepository()


def _checkpoint(turn: int, reasoning: str | None = None) -> dict[str, object]:
    """A Kimi reasoning checkpoint whose reply and reasoning name its turn."""
    checkpoint = parse_provider_continuation_json(
        {
            "schema_version": 1,
            "checkpoint_revision": 1,
            "provider": "moonshot",
            "protocol": "chat_completions",
            "model": "kimi-k3",
            "api_base_url": "https://api.moonshot.ai/v1",
            "state": "complete",
            "rounds": [
                {
                    "assistant_content": f"Reply {turn}",
                    "reasoning_blocks": [reasoning or f"reasoning for turn {turn}"],
                    "calls": [],
                }
            ],
        }
    )
    encoded = dump_provider_continuation_json(checkpoint)
    assert encoded is not None
    value = json.loads(encoded)
    assert isinstance(value, dict)
    return value


def _revision_id(db: CharactersRAGDB, message_id: str) -> str:
    row = (
        db.get_connection()
        .execute(
            """SELECT revision_id FROM console_trace_semantic_revisions
                 WHERE source_message_id = ? ORDER BY revision_sequence DESC LIMIT 1""",
            (message_id,),
        )
        .fetchone()
    )
    assert row is not None
    return str(row[0])


@dataclass
class _SavedKimiChat:
    """A saved conversation whose replies each carry a reasoning checkpoint."""

    db: CharactersRAGDB
    repository: ConsoleTraceRepository
    owner_id: str
    segment_id: str
    conversation_id: str
    policy: FrozenTracePolicy
    # (descriptor, provider value, message id) per saved message, in order.
    messages: list[tuple[SavedRevisionTraceProvenance, dict[str, object], str]]
    # (owner index into ``messages``, checkpoint value) per saved reply.
    checkpoints: list[tuple[int, dict[str, object]]]
    last_message_id: str | None = None

    def add(self, role: str, content: str, checkpoint=None) -> None:
        record: dict[str, object] = {
            "conversation_id": self.conversation_id,
            "sender": role,
            "content": content,
            "parent_message_id": self.last_message_id,
        }
        if checkpoint is not None:
            record["provider_continuation_json"] = json.dumps(checkpoint)
        message_id = self.db.add_message(record)
        assert message_id is not None
        self.last_message_id = message_id
        self.messages.append(
            (
                SavedRevisionTraceProvenance(_revision_id(self.db, message_id)),
                {"role": role, "content": content},
                message_id,
            )
        )
        if checkpoint is not None:
            self.checkpoints.append((len(self.messages) - 1, checkpoint))

    def attachment(self, owner: int) -> DerivedTraceProvenance:
        return DerivedTraceProvenance(
            TraceTransformKind.CONTINUATION_ATTACHMENT,
            (self.messages[owner][0],),
            artifact=ProviderArtifactTraceProvenance(
                TraceProvenanceSource.CONTINUATION, self.policy
            ),
        )

    def request(self, checkpoints=None, messages=None):
        """The provider surface a send of the current chat carries."""
        checkpoints = self.checkpoints if checkpoints is None else checkpoints
        messages = self.messages if messages is None else messages
        message_descriptors = tuple(item[0] for item in messages)
        provenance = ProviderRequestProvenance(
            messages=message_descriptors,
            messages_payload=message_descriptors,
            continuations=tuple(self.attachment(owner) for owner, _ in checkpoints),
            metadata=(request_route_provenance(ConsoleRequestRoute.FRESH),),
        )
        values = tuple(item[1] for item in messages) + tuple(
            value for _, value in checkpoints
        )
        return provenance, values

    def sent(self) -> tuple[list, list]:
        """The messages and checkpoints a send of the current chat carries."""
        return (
            [item[1] for item in self.messages],
            [value for _, value in self.checkpoints],
        )


def _saved_chat(db, repository) -> _SavedKimiChat:
    conversation_id = db.add_conversation({"title": "saved kimi chat"})
    assert conversation_id is not None
    with db.transaction() as cursor:
        segment = repository.create_segment(cursor)
        owner = repository.attach_owner(
            cursor,
            conversation_id=conversation_id,
            root_segment_id=segment.segment_id,
        )
    return _SavedKimiChat(
        db=db,
        repository=repository,
        owner_id=owner.owner_id,
        segment_id=segment.segment_id,
        conversation_id=conversation_id,
        policy=FrozenTracePolicy(new_opaque_id(), "credentials-v1", False, None),
        messages=[],
        checkpoints=[],
    )


def _plan(service, cursor, chat, provenance, values, **kwargs):
    return service.prepare_current_surface_delta(
        cursor,
        owner_id=chat.owner_id,
        segment_id=chat.segment_id,
        route_identity=kwargs.pop("route_identity", ConsoleRequestRoute.FRESH.value),
        preparation_identity=new_opaque_id(),
        provenance=provenance,
        values=values,
        **kwargs,
    )


def _persist(service, cursor, chat, admission, boundary):
    """Bind the admitted boundary to the request and persist it."""
    actual: dict[str, object] = {"api_endpoint": "moonshot", "model": "kimi-k3"}
    actual.update(boundary._provider_request_surface_values())
    bundle = verify_provider_request_shadow(
        actual_kwargs=actual,
        expected_kwargs=dict(actual),
        provenance=boundary.provenance,
        project_handler_kwargs=lambda kwargs: kwargs,
        endpoint_identity="https://api.moonshot.ai/v1",
        preparation_identity=admission.preparation_identity,
        surface_boundary=boundary,
    )
    assert bundle.available, bundle.omission_reason
    return service.persist_request(
        cursor,
        owner_id=chat.owner_id,
        segment_id=chat.segment_id,
        provenance=boundary.provenance,
        bundle=bundle,
        surface_delta=build_verified_surface_delta(
            boundary.provenance, bundle, admission=admission
        ),
    )


def _send(service, chat):
    """Plan and persist one send of the chat's current surface."""
    provenance, values = chat.request()
    with chat.db.transaction() as cursor:
        admission, boundary = _plan(service, cursor, chat, provenance, values)
        persisted = _persist(service, cursor, chat, admission, boundary)
    return admission, persisted


def _read_back(chat, persisted) -> tuple[list, list]:
    """Read one persisted request back from the ledger, as the Trace view does.

    ``ConsoleTraceNativeReader`` rebuilds a traced call's request from its
    surface head and request header; this hands it the ids a call row carries.
    """
    reader = ConsoleTraceNativeReader(chat.db)
    request, omissions = reader._reconstruct_request(  # noqa: SLF001
        chat.db.get_connection().cursor(),
        SimpleNamespace(
            surface_node_id=persisted.surface_head_id,
            request_header_id=persisted.header.header_id,
            segment_id=chat.segment_id,
            policy_id=chat.policy.policy_id,
        ),
    )
    assert omissions == ()
    return (
        list(request["messages_payload"]),
        list(request.get("provider_continuations") or ()),
    )


def _two_traced_turns(db, repository):
    """Turns 1 and 2 of a saved Kimi chat, each traced, plus turn 3's message."""
    chat = _saved_chat(db, repository)
    service = ConsoleTraceService(repository)
    chat.add("user", "Turn 1")
    _send(service, chat)
    chat.add("assistant", "Reply 1", _checkpoint(1))
    chat.add("user", "Turn 2")
    _, turn_two = _send(service, chat)
    chat.add("assistant", "Reply 2", _checkpoint(2))
    chat.add("user", "Turn 3")
    return chat, service, turn_two


def _node_count(chat) -> int:
    return len(
        chat.repository.read_surface_nodes(
            chat.db.get_connection().cursor(), chat.segment_id
        )
    )


@pytest.mark.parametrize("warm", [True, False], ids=["warm", "cold"])
def test_turn_three_appends_the_new_entries_of_each_domain(
    db, repository, warm: bool
) -> None:
    chat, service, turn_two = _two_traced_turns(db, repository)
    if not warm:
        service = ConsoleTraceService(repository)
    assert (
        service.current_surface_checkpoint(
            chat.segment_id,
            expected_head_id=turn_two.surface_head_id,
            expected_route=ConsoleRequestRoute.FRESH.value,
        )
        is not None
    ) is warm

    admission, persisted = _send(service, chat)

    # Exactly reply 2, turn 3 and reply 2's checkpoint: nothing recorded is
    # replaced, and the checkpoint is the NEW reply's, not an earlier one's.
    assert (admission.projection_checkpoint is not None) is warm
    assert admission.replacement_range is None
    assert admission.descriptors == (
        chat.messages[3][0],
        chat.messages[4][0],
        chat.attachment(3),
    )
    assert [node.component_kind for node in persisted.appended_nodes] == [
        "message",
        "message",
        "continuation",
    ]
    assert _read_back(chat, persisted) == chat.sent()


@pytest.mark.parametrize("warm", [True, False], ids=["warm", "cold"])
def test_every_later_turn_reads_back_as_the_request_sent(
    db, repository, warm: bool
) -> None:
    chat = _saved_chat(db, repository)
    service = ConsoleTraceService(repository)
    for turn in range(1, 6):
        if turn > 1:
            chat.add("assistant", f"Reply {turn - 1}", _checkpoint(turn - 1))
        chat.add("user", f"Turn {turn}")
        if not warm:
            service = ConsoleTraceService(repository)
        admission, persisted = _send(service, chat)
        if turn >= 3:
            assert admission.descriptors == (
                chat.messages[-2][0],
                chat.messages[-1][0],
                chat.attachment(len(chat.messages) - 2),
            ), f"turn {turn}"
        if turn >= 2:
            # The frozen policy is stored with the first checkpoint artifact
            # (a real call row stores it at turn 1); the reader needs it.
            assert _read_back(chat, persisted) == chat.sent(), f"turn {turn}"
    # Five turns: the read-back carries four distinct checkpoints, oldest first.
    _, checkpoints = chat.sent()
    assert [item["rounds"][0]["reasoning_blocks"] for item in checkpoints] == [
        [f"reasoning for turn {turn}"] for turn in range(1, 5)
    ]


def _foreign_revision(chat):
    """Turn 1 as an edited copy the ledger never recorded."""
    other = chat.db.add_message(
        {
            "conversation_id": chat.conversation_id,
            "sender": "user",
            "content": "Turn 1, edited",
        }
    )
    messages = list(chat.messages)
    messages[0] = (
        SavedRevisionTraceProvenance(_revision_id(chat.db, other)),
        {"role": "user", "content": "Turn 1, edited"},
        other,
    )
    return chat.request(messages=messages)


def _new_bytes_for_a_saved_revision(chat):
    messages = list(chat.messages)
    messages[0] = (messages[0][0], {"role": "user", "content": "Turn 1, edited"}, "")
    return chat.request(messages=messages)


def _changed_checkpoint_bytes(chat):
    owner, _ = chat.checkpoints[0]
    return chat.request(
        [(owner, _checkpoint(1, reasoning="tampered")), chat.checkpoints[1]]
    )


def _reordered_checkpoints(chat):
    return chat.request([chat.checkpoints[1], chat.checkpoints[0]])


def _new_checkpoint_on_an_earlier_reply(chat):
    owner, _ = chat.checkpoints[0]
    return chat.request(
        [chat.checkpoints[0], (owner, _checkpoint(1, reasoning="a second one"))]
    )


def _dropped_replay(chat):
    return chat.request([])


@pytest.mark.parametrize(
    "changed",
    [
        _foreign_revision,
        _new_bytes_for_a_saved_revision,
        _changed_checkpoint_bytes,
        _reordered_checkpoints,
        _new_checkpoint_on_an_earlier_reply,
        _dropped_replay,
    ],
    ids=lambda changed: changed.__name__.lstrip("_"),
)
@pytest.mark.parametrize("warm", [True, False], ids=["warm", "cold"])
def test_changed_history_is_still_refused(db, repository, changed, warm) -> None:
    chat, service, _ = _two_traced_turns(db, repository)
    if not warm:
        service = ConsoleTraceService(repository)
    before = _node_count(chat)
    provenance, values = changed(chat)

    with pytest.raises(ValueError, match=REFUSED):
        with db.transaction() as cursor:
            _plan(service, cursor, chat, provenance, values)

    assert _node_count(chat) == before


def test_an_edit_the_ledger_recorded_reads_back_as_sent(db, repository) -> None:
    """Dev's edit records a replacement node, so the next send is still exact.

    Editing a saved message appends a replacement for it to the trace surface
    (``update_message``), so the recorded history the planner compares with is
    the edited one. Turn 3 is then an append in each domain against that
    history, and the ledger reads back with the edited text.
    """
    chat, service, _ = _two_traced_turns(db, repository)
    message_id = chat.messages[0][2]
    row = db.get_message_by_id(message_id)
    nodes = _node_count(chat)
    db.update_message(
        message_id,
        {"content": "Turn 1, edited"},
        row["version"],
        preserve_descendants=True,
    )
    assert _node_count(chat) == nodes + 1
    chat.messages[0] = (
        SavedRevisionTraceProvenance(_revision_id(db, message_id)),
        {"role": "user", "content": "Turn 1, edited"},
        message_id,
    )

    admission, persisted = _send(ConsoleTraceService(repository), chat)

    assert len(admission.descriptors) == 3
    assert _read_back(chat, persisted) == chat.sent()


class _LiveNativeCustody:
    """Stands in for a host-issued live native custody that validates."""

    def validate(self, cursor, issued) -> None:
        return None


def _completed_project_turn(chat) -> dict[str, object]:
    return {
        "completed_tool_turn": CompletedToolTurnWitness(
            origin_call_id=new_opaque_id(),
            terminal_call_id=new_opaque_id(),
            assistant_revision_id=chat.messages[3][0].revision_id,
            user_revision_id=chat.messages[4][0].revision_id,
            project_context_count=0,
        )
    }


@pytest.mark.parametrize(
    "scope",
    [
        lambda chat: {"route_identity": ConsoleRequestRoute.TOOL_LOOP.value},
        lambda chat: {"route_identity": ConsoleRequestRoute.CONTINUE.value},
        lambda chat: {"route_identity": ConsoleRequestRoute.REGENERATE.value},
        lambda chat: {"live_native_custody": _LiveNativeCustody()},
        _completed_project_turn,
    ],
    ids=[
        "tool_loop_route",
        "continue_route",
        "regenerate_route",
        "live_native_custody",
        "completed_project_context_turn",
    ],
)
def test_sends_outside_the_amendment_keep_the_existing_rules(
    db, repository, scope
) -> None:
    """The same turn-3 surface is refused when the send is out of scope.

    The amendment covers FRESH and AGENT_FIRST sends without live native
    custody and outside a completed project-context transition; every other
    send falls through to the rules that refused turn 3 before it.
    """
    chat, _, _ = _two_traced_turns(db, repository)
    service = ConsoleTraceService(repository)
    before = _node_count(chat)
    provenance, values = chat.request()

    with pytest.raises(ValueError, match=REFUSED):
        with db.transaction() as cursor:
            _plan(service, cursor, chat, provenance, values, **scope(chat))

    assert _node_count(chat) == before


@pytest.mark.parametrize(
    "request_",
    [
        "unchanged",
        "changed_message",
        "changed_checkpoint",
        "dropped_checkpoint",
        "one_more_checkpoint",
        "regenerate",
    ],
)
def test_a_retry_of_an_unchanged_kimi_request_appends_nothing(
    db, repository, request_
) -> None:
    """ADR-337 amendment 2026-11-29: a Retry whose request is exactly the
    recorded one is admitted over provider continuations, which no re-record
    can span, and appends nothing. A request that changed, and the same
    request of any other action, are refused as before."""
    chat, _ = _three_traced_turns(db, repository)
    # Turn 3's send was the last one traced; its request is sent again.
    chat.messages, chat.checkpoints = chat.messages[:5], chat.checkpoints[:2]
    if request_ == "changed_message":
        chat.messages[4] = (chat.messages[2][0], *chat.messages[4][1:])
    if request_ == "changed_checkpoint":
        chat.checkpoints[1] = (3, _checkpoint(2, "other reasoning"))
    if request_ == "dropped_checkpoint":
        chat.checkpoints = chat.checkpoints[:1]
    if request_ == "one_more_checkpoint":
        chat.checkpoints = [*chat.checkpoints, (3, _checkpoint(2, "one more"))]
    service = ConsoleTraceService(repository)
    before = _node_count(chat)
    provenance, values = chat.request()
    route = ConsoleRequestRoute(
        "regenerate" if request_ == "regenerate" else "retry"
    )
    provenance = replace(provenance, metadata=(request_route_provenance(route),))
    kwargs = {
        "route_identity": route.value,
        "action_user_index": 4,
        "current_turn_id": chat.messages[4][2],
        "current_policy_id": chat.policy.policy_id,
        "retry": route is ConsoleRequestRoute.RETRY,
    }

    if request_ != "unchanged":
        with pytest.raises(ValueError, match=REFUSED):
            with db.transaction() as cursor:
                _plan(service, cursor, chat, provenance, values, **kwargs)
        assert _node_count(chat) == before
        return
    with db.transaction() as cursor:
        admission, boundary = _plan(service, cursor, chat, provenance, values, **kwargs)
        persisted = _persist(service, cursor, chat, admission, boundary)
    assert admission.replacement_range is None
    assert _node_count(chat) == before
    assert _read_back(chat, persisted) == chat.sent()


def test_a_completed_tool_turn_that_changed_nothing_appends_exactly(
    db, repository
) -> None:
    """A witnessed tool turn whose recorded entries all match needs no replacement.

    The hook runs before the completed-tool-turn replacement for a non-project
    witness. That replacement exists to swap a recorded tool-loop tail for the
    saved reply; when every recorded entry already matches, as for a plain
    append, the exact append reads back as the request sent.
    """
    chat, service, _ = _two_traced_turns(db, repository)
    witness = CompletedToolTurnWitness(
        origin_call_id=new_opaque_id(),
        terminal_call_id=new_opaque_id(),
        assistant_revision_id=chat.messages[3][0].revision_id,
        user_revision_id=chat.messages[4][0].revision_id,
    )
    provenance, values = chat.request()
    with db.transaction() as cursor:
        admission, boundary = _plan(
            service, cursor, chat, provenance, values, completed_tool_turn=witness
        )
        persisted = _persist(service, cursor, chat, admission, boundary)

    assert admission.completed_tool_turn is None
    assert admission.replacement_range is None
    assert _read_back(chat, persisted) == chat.sent()


def _three_traced_turns(db, repository):
    """Turns 1-3 traced, plus reply 3 and turn 4's message (two checkpoints)."""
    chat, service, _ = _two_traced_turns(db, repository)
    _send(service, chat)
    chat.add("assistant", "Reply 3", _checkpoint(3))
    chat.add("user", "Turn 4")
    return chat, service


def _spy_on_the_probe(monkeypatch):
    """Record the planner's retained values around each per-domain probe."""
    from tldw_chatbook.Chat import console_trace_domain_append, console_trace_service

    probes: list[dict[str, object]] = []

    def probe(**kwargs):
        retained = kwargs["retained"]
        record: dict[str, object] = {"before": dict(retained), "during": []}
        matches = kwargs["matches"]

        def watched(i: int, j: int) -> bool:
            matched = matches(i, j)
            record["during"].append(dict(retained))
            return matched

        record["result"] = console_trace_domain_append.domain_append_indices(
            **{**kwargs, "matches": watched}
        )
        record["after"] = dict(retained)
        record["retained"] = retained
        probes.append(record)
        return record["result"]

    monkeypatch.setattr(
        console_trace_service,
        "_domain_appends",
        lambda: SimpleNamespace(domain_append_indices=probe),
    )
    return probes


@pytest.mark.parametrize("warm", [True, False], ids=["warm", "cold"])
def test_a_refused_probe_leaves_the_planner_state_as_it_found_it(
    db, repository, monkeypatch, warm: bool
) -> None:
    """Pre-merge review M3, through the real planner and its real ``matches``.

    Turn 4 replays reply 1's checkpoint unchanged and reply 2's with new
    bytes. The probe compares the first (the real ``matches`` records its
    original value in the planner's retained artifact values), then refuses
    on the second. The retained values must be back to what they were before
    the probe, and the send is still refused by the existing rules.
    """
    chat, service = _three_traced_turns(db, repository)
    if not warm:
        service = ConsoleTraceService(repository)
    probes = _spy_on_the_probe(monkeypatch)
    owner, _ = chat.checkpoints[1]
    provenance, values = chat.request(
        [
            chat.checkpoints[0],
            (owner, _checkpoint(2, reasoning="tampered")),
            chat.checkpoints[2],
        ]
    )

    with pytest.raises(ValueError, match=REFUSED):
        with db.transaction() as cursor:
            _plan(service, cursor, chat, provenance, values)

    assert len(probes) == 1
    probe = probes[0]
    assert probe["result"] is None
    assert len(probe["during"]) == 2
    assert len(probe["during"][0]) == len(probe["before"]) + 1, (
        "the matched first checkpoint was recorded during the probe"
    )
    assert probe["after"] == probe["before"]


def test_an_admitted_probe_hands_its_values_to_the_boundary(
    db, repository, monkeypatch
) -> None:
    """The planner passes its own retained values; an admitted probe keeps them."""
    chat, service = _three_traced_turns(db, repository)
    probes = _spy_on_the_probe(monkeypatch)
    handed: list[object] = []
    prepare = ConsoleTraceService.prepare_surface_provenance

    def spy(self, *args, **kwargs):
        handed.append(kwargs["retained_artifact_values"])
        return prepare(self, *args, **kwargs)

    monkeypatch.setattr(ConsoleTraceService, "prepare_surface_provenance", spy)

    admission, persisted = _send(service, chat)

    assert [probe["result"] for probe in probes] == [(5, 6, 9)]
    assert handed == [probes[0]["retained"]]
    assert handed[0] is probes[0]["retained"]
    # Both recorded checkpoints were compared and kept for the boundary.
    assert len(probes[0]["after"]) == len(probes[0]["before"]) + 2
    assert _read_back(chat, persisted) == chat.sent()


@pytest.mark.parametrize("warm", [True, False], ids=["warm", "cold"])
def test_tool_loop_messages_keep_their_place_in_the_admitted_delta(
    db, repository, warm: bool
) -> None:
    """Pre-merge review M5: the delta's tool-loop overlay follows its indices.

    The overlay names provider messages by index. The per-domain delta is not
    a contiguous slice of the request, so each marked message must be named
    by its position in the admitted delta, not by an offset from the flat
    prefix.
    """
    from dataclasses import replace

    chat, service, _ = _two_traced_turns(db, repository)
    if not warm:
        service = ConsoleTraceService(repository)
    provenance, values = chat.request()
    # Mark reply 2 (incoming message 3), one of the two new messages.
    provenance = replace(provenance, tool_loop=(3,))

    with db.transaction() as cursor:
        admission, boundary = _plan(service, cursor, chat, provenance, values)

    assert admission.descriptors == (
        chat.messages[3][0],
        chat.messages[4][0],
        chat.attachment(3),
    )
    # Warm, the delta names reply 2 as its first message; either way the
    # verified surface reads it back as message 3 of the request.
    assert boundary.provenance.tool_loop == (3,)


# --- A Retry's ledger rules (TASK-42555, TASK-33621.171; ADR-337 2026-11-29) --


from Tests.Chat.test_console_trace_action_calls import (  # noqa: E402,F401
    _forge_call,
    _kill,
    ledger,
    make_database,
    make_gateway,
)


@pytest.mark.parametrize("shape", ["own_run", "later_turn", "two_links"])
async def test_a_retry_replaces_only_its_own_turns_rows(
    ledger,  # noqa: F811
    monkeypatch,
    shape,
):
    """A Retry re-records its turn over rows its own runs appended, in one
    link. A later turn's rows, or a range over the link bound, refuse it
    before the provider is asked; the same rows sent by a Regenerate, which
    may remove later turns, are admitted."""
    from tldw_chatbook.Chat import console_trace_service
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleRequestRoute

    hello_id, hello = ledger.message("hello")
    rows = [({"role": "user", "content": "hello"}, hello)]
    await ledger.send(ConsoleRequestRoute.FRESH, rows)
    reply_id, reply = ledger.message("partial", sender="assistant", parent=hello_id)
    replied = [*rows, ({"role": "assistant", "content": "partial"}, reply)]
    if shape == "later_turn":
        later_id, later = ledger.message("later", parent=reply_id)
        ledger.database.set_conversation_active_leaf(ledger.conversation, later_id)
        replied.append(({"role": "user", "content": "later"}, later))
        await ledger.send(ConsoleRequestRoute.FRESH, replied)
    else:
        replied.append(ledger.instruction())
        await ledger.send(ConsoleRequestRoute.CONTINUE, replied)
    if shape == "two_links":
        monkeypatch.setattr(console_trace_service, "MAX_SURFACE_REPLACEMENT_SPAN", 2)
    asked = len(ledger.asked)

    if shape == "own_run":
        assert await ledger.send(ConsoleRequestRoute.RETRY, rows) == ["answered"]
        assert ledger.calls()[-1] == "retry"
        return
    with pytest.raises(TraceCallPersistenceError):
        await ledger.send(ConsoleRequestRoute.RETRY, rows)
    assert ledger.refusals == ["unsupported_surface_change"]
    assert len(ledger.asked) == asked
    assert await ledger.send(ConsoleRequestRoute.REGENERATE, rows) == ["answered"]


#: A saved chat around the retried turn, whose saved active leaf is the later
#: turn's reply: id -> (parent, role, how it stands).
_CHAT = {
    "u0": (None, "user", ""),
    "a0": ("u0", "assistant", ""),
    "turn": ("a0", "user", ""),
    "failed": ("turn", "assistant", ""),
    # on the leaf's branch, below the failed reply
    "later": ("failed", "user", ""),
    "later_reply": ("later", "assistant", ""),
    # deleted, under the failed reply
    "gone": ("failed", "user", "deleted"),
    "gone_reply": ("gone", "assistant", "deleted"),
    # another branch above the turn (an Edit & resend of it)
    "edited": ("a0", "user", ""),
    "edited_reply": ("edited", "assistant", ""),
    "after_edit": ("edited_reply", "user", ""),
    # below another reply of the turn
    "other_reply": ("turn", "assistant", ""),
    "under_other": ("other_reply", "user", ""),
    # roots: a branch of the first message, and a row saved without its parent
    "root_fork": (None, "user", "fork"),
    "flat": (None, "user", ""),
    # not provable
    "orphan": ("missing", "user", ""),
    "dead": ("a0", "assistant", "deleted"),
    "under_dead": ("dead", "user", ""),
    "loop": ("loop_reply", "user", ""),
    "loop_reply": ("loop", "assistant", ""),
}
_OWN, _TURN = ("turn", "artifact"), ("turn", "turn")
#: (turn of the call the row was appended under, the row), in surface order.
#: The call: None when the row is inherited, "" when no call wrote it, "-" when
#: no event did, "!" when another owner's call did. The row: a saved message
#: (its revision), a transform of the user row, another artifact, or "unknown"
#: (a revision the trace lost).
_REMOVED = {
    "the turn's own rows": ([_TURN, _OWN, ("turn", "failed")], True),
    "history first": ([("u0", "u0"), ("after_edit", "a0"), _TURN, _OWN], True),
    "its call wrote history": ([("turn", "u0"), ("turn", "a0"), _TURN], True),
    "unprovable history": ([("wake", "artifact"), ("turn", "flat"), _TURN], True),
    "inherited history": ([(None, "later"), (None, "flat"), _TURN], True),
    "an inherited row": ([_TURN, (None, "artifact")], True),
    # a turn off the branch
    "a deleted turn": (
        [_TURN, ("gone", "gone"), ("gone", "artifact"), ("gone", "gone_reply")],
        True,
    ),
    "another branch": (
        [
            ("after_edit", "edited"),
            ("after_edit", "edited_reply"),
            ("after_edit", "artifact"),
        ],
        True,
    ),
    "a branch recorded again by the turn": ([_TURN, ("turn", "edited")], True),
    "a branch recorded by no saved turn": ([_TURN, ("wake", "edited")], True),
    "a deleted turn's transform first": (
        [("gone", "prompt_mixins"), ("u0", "artifact"), _TURN],
        True,
    ),
    "its user row recorded by a deleted turn": ([("gone", "turn"), _OWN], True),
    "its reply recorded by a deleted turn": ([_TURN, ("gone", "failed")], True),
    "below another reply": (
        [_TURN, ("under_other", "other_reply"), ("under_other", "under_other")],
        True,
    ),
    "another first message": ([_TURN, ("root_fork", "root_fork")], True),
    # a turn on the branch, after the turn's own user row
    "an earlier turn's call": ([_TURN, ("u0", "artifact")], False),
    "an earlier message": ([_TURN, ("turn", "a0")], False),
    "after a transformed user row": (
        [("turn", "prompt_mixins"), ("u0", "artifact")],
        False,
    ),
    "after an active request": ([("turn", "active_request"), ("turn", "a0")], False),
    "a later turn's call": ([_TURN, ("later", "artifact")], False),
    "a later message": ([_TURN, ("turn", "later")], False),
    "a later reply": ([_TURN, ("gone", "later_reply")], False),
    "its reply recorded by a later turn": ([_TURN, ("later", "failed")], False),
    # wherever it sits
    "a later turn's call first": ([("later", "artifact"), _TURN], False),
    "a later message first": ([("turn", "later"), _TURN], False),
    # nothing proves it
    "a row saved without its parent": ([_TURN, ("turn", "flat")], False),
    "a missing parent": ([_TURN, ("turn", "orphan")], False),
    "below a deleted row": ([_TURN, ("turn", "under_dead")], False),
    "a loop of parents": ([_TURN, ("turn", "loop")], False),
    "another chat's message": ([_TURN, ("turn", "elsewhere")], False),
    "a lost revision": ([_TURN, ("turn", "unknown")], False),
    "no saved turn": ([_TURN, ("wake", "artifact")], False),
    "no call": ([_TURN, ("", "artifact")], False),
    "no event": ([_TURN, ("-", "artifact")], False),
    "another owner's call": ([_TURN, ("!", "artifact")], False),
    "a call of a turn saved as a reply": ([_TURN, ("failed", "artifact")], False),
    "a user row saved as a reply": ([_TURN, ("turn", "failed as user")], False),
}


def _removes(removed, *, conversation="c", links=1, chat=_CHAT, leaf="later_reply"):
    """Ask the rule about ``removed``; also count its saved-message reads."""
    import sqlite3
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_trace_redispatch import removes_only_its_turn

    database = sqlite3.connect(":memory:")
    database.executescript(
        "CREATE TABLE conversations (id, active_leaf_message_id);"
        "CREATE TABLE messages (id, conversation_id, parent_message_id, role, "
        "deleted, metadata_json);"
        "CREATE TABLE console_trace_events (segment_id, sequence, event_type, "
        "call_id, surface_node_id, surface_replacement_id);"
        "CREATE TABLE console_trace_surface_nodes (node_id, segment_id, sequence);"
        "CREATE TABLE console_trace_surface_replacements (replacement_id, "
        "replacement_node_id);"
        "CREATE TABLE console_trace_calls (call_id, owner_id, turn_id);"
    )
    database.execute("INSERT INTO conversations VALUES ('c', ?)", (leaf,))
    for name, (parent, role, how) in (
        chat | {"elsewhere": (None, "user", "deleted")}
    ).items():
        database.execute(
            "INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)",
            (
                name,
                "another" if name == "elsewhere" else "c",
                parent,
                role,
                how == "deleted",
                '{"root_fork": true}' if how == "fork" else None,
            ),
        )
    events, entries = 0, []
    for sequence, (turn, row) in enumerate(removed):
        kind = "artifact" if row in ("artifact", *_TRANSFORMS) else "revision"
        source = row if row in _TRANSFORMS else "message"
        entries.append((sequence, sequence, (source, kind, row)))
        if turn is None:
            continue  # a fork's source holds the row
        database.execute(
            "INSERT INTO console_trace_surface_nodes VALUES (?, 's', ?)",
            (f"n{sequence}", sequence),
        )
        if turn == "-":
            continue
        call = f"call{sequence}"
        if turn:
            database.execute(
                "INSERT INTO console_trace_calls VALUES (?, ?, ?)",
                (call, "other" if turn == "!" else "o", "turn" if turn == "!" else turn),
            )
        replacement = f"r{sequence}" if sequence % 2 else None
        if replacement:
            database.execute(
                "INSERT INTO console_trace_surface_replacements VALUES (?, ?)",
                (replacement, f"n{sequence}"),
            )
        for event_type, call_id, node_id, replacement_id in (
            ("call_boundary", call, None, None),
            (
                "surface_replace" if replacement else "surface_append",
                None,
                None if replacement else f"n{sequence}",
                replacement,
            ),
        ):
            events += 1
            database.execute(
                "INSERT INTO console_trace_events VALUES ('s', ?, ?, ?, ?, ?)",
                (events, event_type, call_id, node_id, replacement_id),
            )

    def revision(_cursor, reference):
        message, _as, role = reference.partition(" as ")
        if message == "unknown":
            return None
        saved = chat.get(message, (None, "user"))
        return SimpleNamespace(
            normalized_role=role or saved[1], source_message_id=message
        )

    reads = []
    database.set_trace_callback(
        lambda sql: reads.append(sql) if "FROM messages" in sql else None
    )
    admitted = removes_only_its_turn(
        SimpleNamespace(
            get_semantic_revision=revision,
            get_owner=lambda _cursor, _owner: SimpleNamespace(
                conversation_id=conversation
            ),
        ),
        database.cursor(),
        owner_id="o",
        segment_id="s",
        turn_id="turn",
        removed=entries,
        links=[(0, 1)] * links,
    )
    database.close()
    return admitted, len(reads)


_TRANSFORMS = ("prompt_mixins", "active_request")


def test_which_rows_a_retry_may_remove():
    """ADR-337 (2026-11-29, point 5, with the owner's addition): after its
    turn's own user row a Retry removes only rows its turn's calls wrote, or
    rows of turns the saved messages prove are off the branch; a row of a turn
    still on it never goes. One link, whatever the rows."""
    assert {name: _removes(removed)[0] for name, (removed, _) in _REMOVED.items()} == {
        name: admitted for name, (_, admitted) in _REMOVED.items()
    }
    assert _removes([_TURN, _OWN])[1] == 0  # the usual Retry reads no message
    assert not _removes([_TURN, _OWN], links=2)[0]
    assert not _removes([_TURN, _OWN], conversation=None)[0]
    # An Edit & resend of the first message: only the new root is marked.
    chat = _CHAT | {"u0": (None, "user", "fork")}
    assert _removes([_TURN, ("turn", "flat")], chat=chat)[0]
    # The press found the retried reply last on the active path. Only a turn
    # the saved leaf hangs below says otherwise; a leaf that is unset (the
    # cursor stands on an unsaved notice), at the reply, above it, elsewhere,
    # deleted or lost does not.
    for leaf in (None, "failed", "turn", "a0", "edited_reply", "gone_reply", "lost"):
        for name in ("later", "under_other", "gone", "edited"):
            removed = [_TURN, ("turn", name), (name, "artifact")]
            assert _removes(removed, leaf=leaf)[0], (leaf, name)
        assert not _removes([_TURN, ("turn", "a0")], leaf=leaf)[0], leaf
    assert not _removes([_TURN, ("turn", "under_other")], leaf="under_other")[0]
    assert _removes([_TURN, ("turn", "gone")], leaf="gone")[0]


async def test_what_a_request_begins_is_done_once(monkeypatch):
    """Each provider call of a run (a tool loop's too) reports itself on its
    own thread; the choice, the note and the hook's row follow on the loop,
    for the first one."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat import console_action_capture as capture
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    did = []
    monkeypatch.setattr(
        capture, "_use_up_next_send_choice", lambda *args: did.append(args[-1])
    )

    def append(_session, *, role, content, metadata=None, persist=False):
        did.append((role.value, content, persist))

    reply = SimpleNamespace(
        id="reply", role=ConsoleMessageRole.ASSISTANT, metadata=None
    )
    store = SimpleNamespace(
        append_message=append,
        messages_for_session=lambda _session: [reply],
        persistence=object(),
    )
    signals = SimpleNamespace(provider_dispatch_callback=None)
    stream = {
        "turn_context": SimpleNamespace(session_id="session"),
        "assistant_message_id": "reply",
        "stream_signals": signals,
    }
    capture._OnceSent(
        SimpleNamespace(store=store),
        stream,
        "choice",
        context=capture.HookContextRow(role="user", content="context"),
        notes=("note",),
    )
    await asyncio.to_thread(signals.provider_dispatch_callback)
    await asyncio.to_thread(signals.provider_dispatch_callback)
    await asyncio.sleep(0)
    assert did == ["choice", ("system", "note", False), ("system", "context", True)]

    # A retried message that was only an image, with a later turn.
    did.clear()
    def asked(row_id, content, status="complete"):
        return SimpleNamespace(
            role=ConsoleMessageRole.USER, metadata=None, id=row_id, content=content,
            status=status, persisted_message_id=None,
        )

    user, later = asked("", ""), asked("later", "Later")
    refused = asked("refused", "Refused?", "failed")  # never sent: not named
    store.messages_for_session = lambda _session: [user, refused, reply, later]
    context = capture.HookContextRow(role="user", content="context")
    capture._OnceSent(SimpleNamespace(store=store), stream, None, context=context)
    signals.provider_dispatch_callback()
    await asyncio.sleep(0)
    label = 'Hook context sent with the retry of "an image":'
    assert did[1:] == [("system", f"{label}\ncontext", True)]


async def test_a_retry_whose_chat_closed_while_it_prepared_only_says_so():
    """Its rows are gone before anything is dispatched, with Capture On or Off."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_retry_capture import stream_retry

    def gone(_message_id):
        raise KeyError("gone")

    controller = SimpleNamespace(
        store=SimpleNamespace(get_message=gone),
        _session_closed_result=lambda *, session_id: ("closed", session_id),
    )
    result = await stream_retry(
        controller,
        capture=(None, None),
        turn_context=SimpleNamespace(session_id="session"),
        assistant_message_id="reply",
    )
    assert result == ("closed", "session")


def test_only_an_answered_reply_below_refuses_a_retry():
    """A reply that failed, with partial text or not, and one that holds
    nothing (stopped before any response) are no later messages."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleChatMessage,
        ConsoleMessageRole,
    )
    from tldw_chatbook.Chat.console_retry_capture import _answered

    def answered(status, state, content, role=ConsoleMessageRole.ASSISTANT):
        row = ConsoleChatMessage(
            role=role,
            content=content,
            status=status,
            assistant_generation_state=state,
        )
        store = SimpleNamespace(get_message=lambda _id: row)
        return _answered(SimpleNamespace(store=store), row)

    assert answered("complete", "complete", "An answer.")
    assert answered("stopped", "stopped", "Half an answer.")
    assert not answered("failed", "failed", "Half an answer.")
    assert not answered("complete", "failed", "Half an answer.")  # reopened
    assert not answered("stopped", "stopped", "")
    assert not answered("complete", None, "A note.", ConsoleMessageRole.SYSTEM)


def test_a_retry_with_no_saved_user_turn_is_refused(monkeypatch):
    """A call belongs to a saved user turn; a failed reply without one (a chat
    that opens with a wake or an automatic turn) has none to record."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_action_capture import ACTION_NOT_SENT_COPY
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat import console_action_capture
    from tldw_chatbook.Chat import console_retry_capture as retry
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleTraceCaptureMode

    def refusal(*roles, mode=ConsoleTraceCaptureMode.CAPTURE_ON):
        monkeypatch.setattr(
            console_action_capture, "_capture_mode", lambda *_args: (mode, None)
        )
        rows = [
            SimpleNamespace(
                id=str(index),
                role=user if role == "refused" else role,
                status="failed" if role == "refused" else "complete",
                persisted_message_id=None,
            )
            for index, role in enumerate(roles)
        ]
        store = SimpleNamespace(
            session_is_ephemeral=lambda _session: False,
            messages_for_session=lambda _session: rows,
        )
        capture, refusal = retry.freeze_retry_capture(
            SimpleNamespace(store=store), "session", str(roles.index(reply))
        )
        assert capture == (mode, None)
        return refusal

    user, reply, system = (
        ConsoleMessageRole.USER,
        ConsoleMessageRole.ASSISTANT,
        ConsoleMessageRole.SYSTEM,
    )
    assert refusal(system, reply) == ACTION_NOT_SENT_COPY
    assert refusal(user, reply) is None
    assert refusal(system, reply, mode=ConsoleTraceCaptureMode.CAPTURE_OFF) is None
    # A refused question was never saved: it owns no reply and follows none.
    assert refusal("refused", reply) == ACTION_NOT_SENT_COPY
    assert refusal(user, reply, "refused") is None
    assert refusal(user, reply, user) == ACTION_NOT_SENT_COPY


@pytest.mark.parametrize(
    ("retried", "action"),
    [
        (retried, action)
        for retried in ("retried", "not_retried")
        for action in ("regenerate", "continue", "fresh")
    ]
    + [("retry_killed", "regenerate")],
)
async def test_a_call_from_before_a_retry_no_longer_blocks_its_turn(
    ledger,  # noqa: F811
    retried,
    action,
):
    """A killed call blocks its turn's first calls. A Retry is the user's own
    decision to send again: it goes ahead, records the re-dispatch, and the
    calls before that record block nothing later. Negative controls: without
    the Retry, or over the Retry's own killed call, a first call is refused
    before the provider is asked."""
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleRequestRoute

    hello_id, hello = ledger.message("hello")
    rows = [({"role": "user", "content": "hello"}, hello)]
    await ledger.send(ConsoleRequestRoute.FRESH, rows)
    (killed,) = ledger.database.get_connection().execute(
        "SELECT call_id FROM console_trace_calls"
    ).fetchone()
    _kill(ledger.database, killed)
    if retried != "not_retried":
        assert await ledger.send(ConsoleRequestRoute.RETRY, rows) == ["answered"]
    if retried == "retry_killed":
        (killed,) = ledger.database.get_connection().execute(
            "SELECT call_id FROM console_trace_calls WHERE route_identity = 'retry'"
        ).fetchone()
        _kill(ledger.database, killed)
    _, reply = ledger.message("partial", sender="assistant", parent=hello_id)
    if action == "continue":
        rows = [
            *rows,
            ({"role": "assistant", "content": "partial"}, reply),
            ledger.instruction(),
        ]
    asked = len(ledger.asked)

    if retried == "retried":
        assert await ledger.send(ConsoleRequestRoute(action), rows) == ["answered"]
    else:
        with pytest.raises(TraceCallPersistenceError):
            await ledger.send(ConsoleRequestRoute(action), rows)
        assert ledger.refusals == ["trace_fresh_turn_requires_owned_recovery"]
        assert len(ledger.asked) == asked
    with ledger.database.transaction() as cursor:
        records = cursor.execute(
            "SELECT r.turn_id, c.route_identity, b.sequence - r.sequence "
            "FROM console_trace_events r JOIN console_trace_events b "
            "ON b.segment_id = r.segment_id AND b.event_type = 'call_boundary' "
            "JOIN console_trace_calls c ON c.call_id = b.call_id "
            "WHERE r.event_type = 'turn_boundary' AND c.route_identity = 'retry'"
        ).fetchall()
    assert [tuple(row) for row in records] == (
        [] if retried == "not_retried" else [(hello_id, "retry", 1)]
    )


@pytest.mark.parametrize(
    "call",
    ["dispatched", "reserved", "answering", "another_turns", "a_childs"],
)
async def test_a_retry_anyway_closes_only_its_own_turns_unknown_calls(
    ledger,  # noqa: F811
    call,
):
    """Only a dispatched call of the retried turn without a response is closed
    (as delivery unknown, with its outcome event). A reservation and a call
    whose response started have their own settlement, and another turn's or a
    spawned child's call is not the one the user confirmed."""
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleRequestRoute
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository
    from tldw_chatbook.Chat.console_trace_settlement import (
        ConsoleTraceSettlementCoordinator,
    )

    hello_id, hello = ledger.message("hello")
    other_id, _other = ledger.message("elsewhere")
    await ledger.send(
        ConsoleRequestRoute.FRESH, [({"role": "user", "content": "hello"}, hello)]
    )
    connection = ledger.database.get_connection()
    call_id, owner_id, segment_id = connection.execute(
        "SELECT call_id, owner_id, segment_id FROM console_trace_calls"
    ).fetchone()
    _forge_call(
        ledger.database,
        call_id,
        "outcome=NULL, usage_json=NULL, settled_at=NULL, "
        + {
            "reserved": "state='reserved', dispatch_started_at=NULL, "
            "response_started_at=NULL",
            "answering": "state='response_started'",
        }.get(call, "state='dispatch_started', response_started_at=NULL"),
    )
    if call == "a_childs":
        with ledger.database.transaction() as cursor:
            cursor.execute("DROP TRIGGER console_trace_child_segments_insert_guard")
            cursor.execute(
                "INSERT INTO console_trace_child_segments"
                "(segment_id, owner_id, turn_id, run_id) VALUES (?, ?, ?, 'child')",
                (segment_id, owner_id, hello_id),
            )

    closed = ConsoleTraceSettlementCoordinator(
        ConsoleTraceRepository()
    ).close_unknown_deliveries(
        ledger.database,
        conversation_id=ledger.conversation,
        turn_id=other_id if call == "another_turns" else hello_id,
        occurred_at="2026-11-29T00:00:00Z",
    )

    closes = call == "dispatched"
    assert [row.call_id for row in closed] == [call_id] * closes
    (state,) = connection.execute(
        "SELECT state FROM console_trace_calls"
    ).fetchone()
    assert (state == "dispatch_unknown") is closes
    (outcomes,) = connection.execute(
        "SELECT COUNT(*) FROM console_trace_events "
        "WHERE event_type = 'call_outcome' AND call_id = ?",
        (call_id,),
    ).fetchone()
    assert outcomes == 1 + closes
