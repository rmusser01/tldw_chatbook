"""Production ownership for normalized Console provider-call boundaries."""

from __future__ import annotations

import asyncio
import functools
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

from tldw_chatbook.Chat.console_prepared_request import PreparedProviderRequest
from tldw_chatbook.Chat.console_trace_continuation import (
    LiveNativeContinuationCustody,
    answering_stream_fallback,
    failed_stream_fallback_parent,
    fallback_parent,
    falls_back_from,
    run_chains,
)
from tldw_chatbook.Chat.console_trace_child_fallback import child_fallback_admits
from tldw_chatbook.Chat.console_trace_errors import (
    TraceReservationRefused,
    TraceSurfaceChangeRefused,
)
from tldw_chatbook.Chat.console_trace_final_values import (
    CompletedToolTurnWitness,
    _checkpoint_semantic_value,
)
from tldw_chatbook.Chat.console_trace_models import TraceCallState, new_opaque_id
from tldw_chatbook.Chat.console_trace_provenance import (
    ConsoleRequestRoute,
    DerivedTraceProvenance,
    ProviderRequestProvenance,
    RequestRouteTraceProvenance,
    SavedRevisionTraceProvenance,
    TraceProvenance,
    TraceTransformKind,
    completed_replay_source_revision_id,
    current_turn_source_revision_id,
    frozen_policy_from_provenance,
    is_turn_context_descriptor,
    route_action,
    turn_context_source,
    route_redispatches,
    stream_fallback_route_provenance,
    saved_response_source_revision_id,
)
from tldw_chatbook.Chat.console_trace_action_calls import (
    action_turn_revision_id,
    after_action_call,
    continued_turn_index,
)
from tldw_chatbook.Chat.console_trace_redispatch import record_redispatch
from tldw_chatbook.Chat.console_trace_repository import (
    ConsoleTraceRepository,
    TraceCallRecord,
)
from tldw_chatbook.Chat.console_trace_service import (
    ConsoleTraceCallBoundary,
    ConsoleTraceService,
    TraceCallIdentity,
    TraceCallPersistenceError,
    _is_rendered_system_row,
)
from tldw_chatbook.Provider_Contract.provider_continuation import (
    ContinuationRestoreTarget,
    parse_provider_continuation_json,
    validate_continuation_restore,
)
from tldw_chatbook.DB.base_db import operation_owned_connection, worker_owned_connection

REVISION_OWNER_LOOKUP_BATCH_SIZE = 256


@dataclass
class _AgentTraceConnections:
    thread: threading.Thread
    task: asyncio.Task
    stack: ExitStack
    databases: set = field(default_factory=set)
    active: bool = True


_model_trace_owner: ContextVar[_AgentTraceConnections | None] = ContextVar(
    "model_trace_owner", default=None
)


@contextmanager
def agent_trace_connections() -> Iterator[None]:
    """Own handles lazily for one provider call on its exclusive agent loop."""
    with ExitStack() as stack:
        owner = _AgentTraceConnections(
            threading.current_thread(), asyncio.current_task(), stack
        )
        token = _model_trace_owner.set(owner)
        try:
            yield
        finally:
            owner.active = False
            _model_trace_owner.reset(token)


@contextmanager
def _reservation_connection(database) -> Iterator[None]:
    owner = _model_trace_owner.get()
    if (
        owner is not None
        and owner.active
        and owner.thread is threading.current_thread()
        and owner.task is asyncio.current_task()
    ):
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

        if type(database) is CharactersRAGDB and database not in owner.databases:
            owner.stack.enter_context(worker_owned_connection(database))
            owner.databases.add(database)
    with operation_owned_connection(database):
        yield


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@contextmanager
def _rolled_back_refusal() -> Iterator[None]:
    """Type a refusal raised inside the reservation transaction (TASK-33621.6).

    Enter it OUTSIDE ``database.transaction()``: a ``ValueError`` reaches it
    only after that transaction rolled back successfully (a failed rollback
    or commit raises the database's own error, which passes through as an
    unknown outcome), so nothing was reserved. Before this, a refused retry
    (``trace_tool_chain_unavailable``, ``trace_revision_unavailable``) read
    as reservation status "unknown": Cancel refused, and Retry capture
    opened a false unknown-delivery panel.
    """
    try:
        yield
    except (TraceReservationRefused, TraceSurfaceChangeRefused):
        raise
    except ValueError as exc:
        code = exc.args[0] if len(exc.args) == 1 and type(exc.args[0]) is str else ""  # noqa: E721 - refuse string subclasses at the diagnostic boundary
        raise TraceReservationRefused(code or "trace_reservation_refused") from exc


def _saved_revision_ids(descriptor: TraceProvenance) -> Iterator[str]:
    if type(descriptor) is SavedRevisionTraceProvenance:
        yield descriptor.revision_id
    elif type(descriptor) is DerivedTraceProvenance:
        for nested in descriptor.inputs:
            yield from _saved_revision_ids(nested)


def _current_text_revision_ids(descriptor: TraceProvenance) -> Iterator[str]:
    if type(descriptor) is DerivedTraceProvenance:
        if descriptor.transform in {
            TraceTransformKind.CURRENT_TURN_TEXT,
            TraceTransformKind.PROMPT_MIXINS,
        }:
            yield descriptor.inputs[0].revision_id
        else:
            for nested in descriptor.inputs:
                yield from _current_text_revision_ids(nested)


#: The refusals a re-record may lift (ADR-337 amendment 2026-11-30).
_REFUSALS_A_RERECORD_MAY_LIFT = frozenset(
    {
        "unsupported_surface_change",
        "surface_prefix_mismatch",
        "completed_tool_turn_unavailable",
        "completed_tool_turn_revision",
        "completed_tool_turn_lineage",
        "completed_tool_turn_range",
    }
)


def _before_turn_context(
    provenance: ProviderRequestProvenance,
    request: PreparedProviderRequest,
    index: int,
) -> int:
    """Return the index of the last provider row at or before ``index`` that is
    not turn context.

    A startup rider is provider-only context appended to the current user
    turn. Require both the app's row marker and its typed provenance; never
    search backwards past an ordinary unsaved user message. A run hook's
    context row rides the turn the same way (ADR-337 amendment 2026-11-30,
    TASK-33620.1.18.1.9): its marker and its source must agree.

    Raises:
        ValueError: ``trace_turn_unavailable`` when a marker and a source
            disagree, or no row is left.
    """
    while index >= 0:
        descriptor = provenance.messages_payload[index]
        message = request.messages_payload[index]
        tagged_source = turn_context_source(message)
        context_artifact = is_turn_context_descriptor(descriptor)
        if tagged_source is None and not context_artifact:
            break
        if not (
            context_artifact
            and descriptor.source is tagged_source
            and message.get("role") == "user"
        ):
            raise ValueError("trace_turn_unavailable")
        index -= 1
    if index < 0:
        raise ValueError("trace_turn_unavailable")
    return index


class ConsoleTraceBoundaryFactory:
    """Create normalized call boundaries from provider-prepared requests.

    One process-wide instance owns the service surface capability cache. The
    database remains authoritative; the cache only avoids replaying unchanged
    provider values when extending a live segment.

    Args:
        database: Transaction-owning Chat database.
        repository: Optional shared normalized trace repository.
        service: Optional shared trace service.
    """

    def __init__(
        self,
        database: object,
        *,
        repository: ConsoleTraceRepository | None = None,
        service: ConsoleTraceService | None = None,
    ) -> None:
        self.database = database
        self.repository = repository or ConsoleTraceRepository()
        self.service = service or ConsoleTraceService(self.repository)
        self._lock = threading.RLock()

    def _verify_owned_reservation(
        self,
        cursor: sqlite3.Cursor,
        boundary: ConsoleTraceCallBoundary,
        accepted_preparation: object,
    ) -> TraceCallRecord:
        """Read exact live ownership without issuing or retiring a capability."""
        if (
            type(boundary) is not ConsoleTraceCallBoundary
            or boundary._factory is not self
            or boundary._accepted_preparation is not accepted_preparation
            or accepted_preparation is None
            or boundary.dispatch_started
            or boundary._recovery_transferred
            or boundary.dispatch_outcome == "unknown"
            or boundary._reserved is None
            or not isinstance(boundary._request, PreparedProviderRequest)
            or boundary._request.semantic.provenance is None
        ):
            raise ValueError("trace_recovery_owner")
        reserved = self.repository.get_call(cursor, boundary._reserved.call_id)
        latest = self.repository.get_latest_call_boundary(cursor, boundary.identity.segment_id)
        tail = self.service._effective_surface_tail(cursor, boundary.identity.segment_id)
        if (
            reserved != boundary._reserved
            or reserved is None
            or reserved.state is not TraceCallState.RESERVED
            or latest is None or latest.call_id != reserved.call_id
            or (None if tail is None else tail.node_id)
            != boundary.admission.predecessor_surface_head_id
            or any(value is not None for value in (
                reserved.surface_node_id, reserved.request_header_id,
                reserved.provider_name, reserved.model_name, reserved.route_identity,
                reserved.dispatch_started_at, reserved.response_started_at,
                reserved.settled_at, reserved.provider_inactive_at,
                reserved.outcome, reserved.usage,
            ))
            or self.repository.get_response_link(cursor, reserved.call_id) is not None
            or cursor.execute(
                "SELECT COUNT(*) FROM console_trace_events WHERE event_type = 'call_boundary' AND call_id = ?",
                (reserved.call_id,),
            ).fetchone()[0] != 1
        ):
            raise ValueError("trace_recovery_reservation")
        revision = self.repository.get_semantic_revision(cursor, boundary._current_revision_id)
        owner = self.repository.get_owner(cursor, reserved.owner_id)
        policy = frozen_policy_from_provenance(boundary._request.semantic.provenance)
        if (
            revision is None
            or owner is None
            or latest.semantic_revision_id != boundary._current_revision_id
            or revision.source_message_id != reserved.turn_id
            or self.repository.get_attached_owner_by_conversation(
                cursor,
                revision.source_conversation_id,
            )
            != owner
            or policy.policy_id != reserved.policy_id
            or self.repository.get_policy(cursor, policy.policy_id) != policy
        ):
            raise ValueError("trace_recovery_revision")
        return reserved

    def _verify_owned_recovery(
        self, boundary: ConsoleTraceCallBoundary, accepted_preparation: object,
    ) -> None:
        """Prove safe local re-entry; transport still requires full preparation."""
        try:
            with self._lock, operation_owned_connection(self.database), self.database.transaction() as cursor:
                self._verify_owned_reservation(cursor, boundary, accepted_preparation)
        except Exception:  # noqa: BLE001 - failed proof cannot expose database/provider details
            raise TraceCallPersistenceError(boundary=boundary) from None

    def _recover_owned_boundary(
        self,
        boundary: ConsoleTraceCallBoundary,
        accepted_preparation: object,
        request: PreparedProviderRequest,
        resolution: object,
        route: object,
    ) -> ConsoleTraceCallBoundary:
        """Reverify the exact live owner's reservation without allocating a call."""
        provenance = request.provenance
        route_identity = getattr(route, "value", None)
        if route is ConsoleRequestRoute.LLAMA_FALLBACK and provenance is not None:
            original = next((item for item in provenance.metadata
                             if type(item) is RequestRouteTraceProvenance), None)
            if original is not None:
                projected = stream_fallback_route_provenance(
                    original, provider=resolution.provider,
                    execution_key=getattr(resolution, "execution_key", ""),
                    has_tools=bool(request.tools),
                )
                route_identity = projected.route.value
                provenance = replace(provenance, metadata=tuple(
                    projected if type(item) is RequestRouteTraceProvenance else item
                    for item in provenance.metadata
                ))
        try:
            if (
                type(boundary) is not ConsoleTraceCallBoundary
                or boundary._factory is not self
                or boundary._accepted_preparation is not accepted_preparation
                or accepted_preparation is None
                or boundary._request != request
                or boundary._resolution != resolution
                or boundary.admission.route_identity != route_identity
                or boundary.dispatch_started
                or boundary._recovery_transferred
                or boundary.dispatch_outcome == "unknown"
                or boundary._reserved is None
                or request.provenance is None
                or request.semantic.provenance is None
            ):
                raise ValueError("trace_recovery_owner")
            with (
                nullcontext()
                if request.live_native_custody is None
                else request.live_native_custody.scope(),
                self._lock,
                operation_owned_connection(self.database),
            ):
                with self.database.transaction(immediate=True) as cursor:
                    reserved = self._verify_owned_reservation(
                        cursor, boundary, accepted_preparation,
                    )
                    # Remove the original verifier before a replacement can exist.
                    boundary._retired = True
                    self.service._retire_preparation(boundary.admission)
                    admission, surface = self.service.prepare_current_surface_delta(
                        cursor,
                        owner_id=reserved.owner_id,
                        segment_id=reserved.segment_id,
                        route_identity=boundary.admission.route_identity,
                        preparation_identity=new_opaque_id(),
                        provenance=provenance,
                        values=tuple(request.messages_payload)
                        + tuple(
                            _checkpoint_semantic_value(group.checkpoint)
                            for group in request.continuation_groups
                        ),
                        completed_tool_turn=boundary.admission.completed_tool_turn,
                        live_native_custody=boundary.admission.live_native_custody,
                        live_native_ordinal=boundary.admission.live_native_ordinal,
                        live_native_previous_call_id=(
                            None
                            if boundary.admission.live_native is None
                            else boundary.admission.live_native.previous_call_id
                        ),
                        current_turn_id=reserved.turn_id,
                        current_policy_id=reserved.policy_id,
                        reserved_call=reserved,
                        known_credentials=(getattr(resolution, "api_key", None) or "",),
                        fork=next(
                            (
                                item.fork
                                for item in provenance.metadata
                                if type(item) is RequestRouteTraceProvenance
                            ),
                            None,
                        ),
                    )
                recovered = ConsoleTraceCallBoundary(
                    service=self.service, database=self.database, identity=boundary.identity,
                    admission=admission, occurred_at_factory=_utc_now,
                    surface_boundary=surface, _reserved=reserved,
                    _factory=self, _request=request, _resolution=resolution,
                    _current_revision_id=boundary._current_revision_id,
                    _accepted_preparation=accepted_preparation,
                )
                # Verifier retirement happens before reconstruction, but the
                # reservation owner transfers only once a replacement exists.
                boundary._recovery_transferred = True
                return recovered
        except Exception:  # noqa: BLE001 - recovery errors are content-free owned failures
            raise TraceCallPersistenceError(boundary=boundary) from None

    def __call__(
        self,
        request: PreparedProviderRequest,
        _resolution: object,
        route: object,
    ) -> ConsoleTraceCallBoundary:
        """Create one durable boundary for a prepared provider request.

        Args:
            request: Prepared request carrying normalized trace provenance.
            _resolution: Provider resolution supplying transient known credentials.
            route: Dispatch route, when the caller has resolved one.

        Returns:
            ConsoleTraceCallBoundary: Boundary owned by the request's current turn.

        Raises:
            TypeError: If ``request`` is not a prepared provider request.
            ValueError: If required trace provenance or ownership is unavailable.
        """
        if not isinstance(request, PreparedProviderRequest):
            raise TypeError("request")
        provenance = request.provenance
        semantic_provenance = request.semantic.provenance
        if not isinstance(provenance, ProviderRequestProvenance):
            raise ValueError("trace_provenance_unavailable")
        if semantic_provenance is None:
            raise ValueError("trace_policy_unavailable")
        route_record = next(
            (
                item
                for item in provenance.metadata
                if type(item) is RequestRouteTraceProvenance
            ),
            None,
        )
        if route_record is None:
            raise ValueError("trace_route_unavailable")
        route_identity = route_record.route.value
        requested_route = getattr(route, "value", None)
        resent_tool_loop = False
        if requested_route is not None and requested_route != route_identity:
            if route is not ConsoleRequestRoute.LLAMA_FALLBACK:
                raise ValueError("trace_route_mismatch")
            fallback_route = stream_fallback_route_provenance(
                route_record, provider=_resolution.provider,
                execution_key=getattr(_resolution, "execution_key", ""),
                has_tools=bool(request.tools),
            )
            provenance = replace(
                provenance,
                metadata=tuple(
                    fallback_route
                    if type(item) is RequestRouteTraceProvenance
                    else item
                    for item in provenance.metadata
                ),
            )
            # TASK-42530: a llama.cpp resend of a tool-loop call, on its own
            # run, keeps the loop's turn; it must repeat the failed call.
            resent_tool_loop = (
                route_record.route is ConsoleRequestRoute.TOOL_LOOP
                and fallback_route.route is ConsoleRequestRoute.LLAMA_FALLBACK
            )
            route_record = fallback_route
            route_identity = fallback_route.route.value
        message_revision_ids = tuple(
            revision_id
            for descriptor in provenance.messages_payload
            for revision_id in _saved_revision_ids(descriptor)
        )
        # TASK-41310: a spawned child's rows are its own (no saved revision);
        # its route names the spawning turn, whose owner traces the child in
        # the child's own segment.
        child_turn_revision_id = route_record.parent_revision_id
        if child_turn_revision_id is not None:
            if message_revision_ids:
                raise ValueError("trace_child_owner")
            message_revision_ids = (child_turn_revision_id,)
        if not message_revision_ids:
            raise ValueError("trace_owner_unavailable")
        active_descriptor_index = _before_turn_context(
            provenance, request, len(provenance.messages_payload) - 1
        )
        skipped_project_context = (
            active_descriptor_index < len(provenance.messages_payload) - 1
        )
        # Native reasoning adds one unsaved assistant row even on a fresh
        # route. A combined answer prefix shares that same row.
        native_prefill = request.reasoning_prefill is not None
        if native_prefill or route_record.route is ConsoleRequestRoute.DIRECT_PREFILL:
            if (
                active_descriptor_index < 1
                or request.messages_payload[active_descriptor_index].get("role")
                != "assistant"
            ):
                raise ValueError("trace_prefill_unavailable")
            # The final provider row is an unsaved response prefill. The
            # preceding active user revision still owns the durable turn,
            # past a run hook's context, which the prefill follows.
            prefill_index = active_descriptor_index
            active_descriptor_index = _before_turn_context(
                provenance, request, prefill_index - 1
            )
            skipped_project_context |= active_descriptor_index < prefill_index - 1
        if (
            skipped_project_context
            and route_record.route is not ConsoleRequestRoute.TOOL_LOOP
            and not resent_tool_loop
        ):
            active_start = (
                len(request.messages_payload)
                - len(request.semantic.active_request)
                - int(native_prefill)
            )
            if (
                active_descriptor_index < active_start
                or request.messages_payload[active_descriptor_index].get("role")
                != "user"
            ):
                raise ValueError("trace_turn_unavailable")
        # ADR-337 amendment 2026-11-26 (TASK-42560): an action's call names
        # its action (Retry's since 2026-11-29). A Continue ends with an
        # instruction after the saved reply it extends; the call belongs to
        # the user that reply answers.
        action = route_action(route_record)
        first_action_call = action is not None and route_record.route in {
            ConsoleRequestRoute.AGENT_FIRST,
            action,
        }
        if first_action_call:
            continued_user = continued_turn_index(
                provenance.messages_payload,
                request.messages_payload,
                active_descriptor_index,
                action,
            )
            if continued_user is not None:
                active_descriptor_index = continued_user
        active_revision_ids = tuple(
            _saved_revision_ids(provenance.messages_payload[active_descriptor_index])
        )
        tool_loop = route_record.route is ConsoleRequestRoute.TOOL_LOOP
        if tool_loop or resent_tool_loop or child_turn_revision_id is not None:
            # Tool results are provider artifacts, not a new saved user turn.
            # This candidate must match the durable chain origin below; it is
            # never sufficient on its own to admit continuation ownership.
            active_revision_ids = message_revision_ids[-1:]
        if action is not None and not first_action_call:
            # A later call of a Continue's run carries the reply after the
            # user; the run's turn is still that user (rechecked below).
            turn_revision_id = action_turn_revision_id(
                provenance.messages_payload, request.messages_payload
            )
            active_revision_ids = (
                () if turn_revision_id is None else (turn_revision_id,)
            )
        if len(active_revision_ids) != 1:
            raise ValueError("trace_turn_unavailable")
        has_current_text_transform = False
        for index, descriptor in enumerate(provenance.messages_payload):
            transformed_sources = tuple(_current_text_revision_ids(descriptor))
            has_current_text_transform |= bool(transformed_sources)
            if transformed_sources and (
                transformed_sources != active_revision_ids
                or (
                    not (tool_loop or resent_tool_loop)
                    and index != active_descriptor_index
                )
                or request.messages_payload[index].get("role") != "user"
            ):
                raise ValueError("trace_current_transform_owner")
        revision_ids = message_revision_ids + tuple(
            revision_id
            for descriptor in provenance.continuations
            for revision_id in _saved_revision_ids(descriptor)
        )
        policy = frozen_policy_from_provenance(semantic_provenance)
        preparation_identity = new_opaque_id()
        # Both route identities are canonical UUIDv4 strings. Bind their pair
        # durably, without a process cache or a second ownership table.
        run_id = (
            f"{route_record.actor_id}:{route_record.chain_id}"
            if route_record.chain_id is not None
            else new_opaque_id()
        )
        idempotency_key = new_opaque_id()
        call_sequence = 0
        reserved = None
        failed_call_retry = False
        answer = None
        with (
            nullcontext()
            if request.live_native_custody is None
            else request.live_native_custody.scope(),
            self._lock,
            _reservation_connection(self.database),
        ):
            with (
                _rolled_back_refusal(),
                self.database.transaction(immediate=True) as cursor,  # type: ignore[attr-defined]
            ):
                unique_revision_ids = tuple(dict.fromkeys(revision_ids))
                rows = []
                for offset in range(
                    0,
                    len(unique_revision_ids),
                    REVISION_OWNER_LOOKUP_BATCH_SIZE,
                ):
                    batch = unique_revision_ids[
                        offset : offset + REVISION_OWNER_LOOKUP_BATCH_SIZE
                    ]
                    rows.extend(
                        cursor.execute(
                            """SELECT revision_id, source_conversation_id, source_message_id
                                 FROM console_trace_semantic_revisions
                                WHERE revision_id IN ({})""".format(
                                ",".join("?" for _ in batch)
                            ),
                            batch,
                        ).fetchall()
                    )
                by_revision = {str(row[0]): (str(row[1]), str(row[2])) for row in rows}
                missing = [r for r in unique_revision_ids if r not in by_revision]
                if missing:
                    # TASK-34100.5 AC#7: name the opaque ids (no content) so
                    # the intermittent first-send failure can be traced.
                    from loguru import logger

                    logger.warning(
                        "Console trace reservation found no saved revision row "
                        "(missing={}, active_missing={}, present={}/{})",
                        missing,
                        [r for r in active_revision_ids if r in missing],
                        len(by_revision),
                        len(unique_revision_ids),
                    )
                    raise ValueError("trace_revision_unavailable")
                current_revision_id = active_revision_ids[0]
                conversation_id, turn_id = by_revision[current_revision_id]
                if route_record.chain_id is not None:
                    call_sequence = self.repository.read_next_call_sequence(
                        cursor, run_id
                    )
                    if route_record.route is ConsoleRequestRoute.AGENT_FIRST and call_sequence != 0:
                        # Only the exact owned recovery path may reuse a primary
                        # reservation. A cold invocation is not its continuation.
                        raise ValueError("trace_primary_run_already_started")
                owner = self.repository.get_attached_owner_by_conversation(
                    cursor,
                    conversation_id,
                )
                segment_id = None if owner is None else owner.root_segment_id
                if child_turn_revision_id is not None:
                    # The child's own segment, keyed by its chain identity.
                    child = (
                        None
                        if owner is None
                        else self.repository.get_child_segment(cursor, run_id)
                    )
                    if (
                        child is None
                        and owner is not None
                        and route_record.route is ConsoleRequestRoute.AGENT_FIRST
                    ):
                        # A later chain of the child is its preset fallback
                        # (ADR-337 amendment 2026-11-26, TASK-42564).
                        if (
                            child_fallback_admits(
                                cursor,
                                self.repository,
                                run_id=run_id,
                                owner_id=owner.owner_id,
                                turn_id=turn_id,
                                policy_id=policy.policy_id,
                                provider=getattr(_resolution, "execution_key", None)
                                or _resolution.provider,
                                model=_resolution.model,
                            )
                            is False
                        ):
                            raise ValueError("trace_child_segment_unavailable")
                        child = self.repository.create_child_segment(
                            cursor,
                            owner_id=owner.owner_id,
                            turn_id=turn_id,
                            run_id=run_id,
                        )
                    if child is None or (child.owner_id, child.turn_id) != (
                        owner.owner_id,
                        turn_id,
                    ):
                        raise ValueError("trace_child_segment_unavailable")
                    segment_id = child.segment_id
                if (
                    owner is not None
                    and child_turn_revision_id is None
                    and (
                        route_record.route
                        in {
                            ConsoleRequestRoute.FRESH,
                            ConsoleRequestRoute.AGENT_FIRST,
                        }
                        or first_action_call
                    )
                    # A Retry or a Resend is the user's own decision to send
                    # the turn again (ADR-337 amendment 2026-11-29, point 8),
                    # and so is a held Retry response (ADR-337 amendment
                    # 2026-11-30, owner decision 11; TASK-33621.213).
                    and not (
                        first_action_call
                        and route_redispatches(route_record)
                        or route_record.held
                    )
                    and self.repository.has_unresolved_call_for_turn(
                        cursor, owner_id=owner.owner_id, turn_id=turn_id
                    )
                ):
                    raise ValueError("trace_fresh_turn_requires_owned_recovery")
                fallback = None
                if tool_loop and call_sequence == 0 and owner is not None:
                    # TASK-42525: a provider fallback's new chain of the run.
                    latest_call = self.repository.get_latest_call_boundary(
                        cursor, segment_id
                    )
                    fallback = fallback_parent(
                        self.repository,
                        cursor,
                        None
                        if latest_call is None
                        else self.repository.get_call(cursor, latest_call.call_id),
                        run_id=run_id,
                    )
                if tool_loop:
                    origin, _ = run_chains(
                        self.repository,
                        cursor,
                        run_id if fallback is None else fallback.run_id,
                    )
                    if (
                        origin is None
                        or owner is None
                        or origin.route_identity
                        != ConsoleRequestRoute.AGENT_FIRST.value
                        or (
                            origin.owner_id,
                            origin.segment_id,
                            origin.turn_id,
                            origin.policy_id,
                        )
                        != (
                            owner.owner_id,
                            segment_id,
                            turn_id,
                            policy.policy_id,
                        )
                    ):
                        raise ValueError("trace_tool_chain_unavailable")
                    origin_pins = cursor.execute(
                        "SELECT semantic_revision_id FROM console_trace_events "
                        "WHERE call_id = ? AND event_type = 'call_boundary'",
                        (origin.call_id,),
                    ).fetchall()
                    if (
                        len(origin_pins) != 1
                        or (
                            origin_pins[0][0] is not None
                            and origin_pins[0][0] != current_revision_id
                        )
                        or (has_current_text_transform and origin_pins[0][0] is None)
                    ):
                        raise ValueError("trace_tool_chain_source_mismatch")
                    previous = fallback or self.repository.get_call_by_logical_identity(
                        cursor,
                        owner_id=owner.owner_id,
                        segment_id=segment_id,
                        turn_id=turn_id,
                        run_id=run_id,
                        call_sequence=call_sequence - 1,
                    )
                    tail = self.repository.get_surface_tail(cursor, segment_id)
                    latest_call = self.repository.get_latest_call_boundary(
                        cursor, segment_id
                    )
                    # TASK-42530: the llama.cpp resend that bore the response
                    # the failed streamed ``previous`` did not.
                    answer = (
                        answering_stream_fallback(self.repository, cursor, previous)
                        if previous is not None
                        and latest_call is not None
                        and latest_call.call_id != previous.call_id
                        else None
                    )
                    if (
                        previous is None
                        or latest_call is None
                        or (
                            latest_call.call_id != previous.call_id
                            # TASK-42472 AC#8: the retry repeats the streamed
                            # call, not its failed llama.cpp resend.
                            and getattr(
                                failed_stream_fallback_parent(
                                    self.repository, cursor, latest_call.call_id
                                ),
                                "call_id",
                                None,
                            )
                            != previous.call_id
                            and getattr(answer, "call_id", None) != latest_call.call_id
                        )
                        # Agent response settlement may still be queued when
                        # its next tool call begins; a response-bearing call
                        # already provides durable ownership for that chain.
                        or previous.state
                        not in {
                            TraceCallState.RESPONSE_STARTED,
                            TraceCallState.COMPLETE,
                            TraceCallState.ERROR,
                        }
                        or previous.policy_id != policy.policy_id
                        or tail is None
                        or previous.surface_node_id != tail.node_id
                    ):
                        raise ValueError("trace_tool_chain_unavailable")
                    failed_call_retry = (
                        previous.state is TraceCallState.ERROR and answer is None
                    )
                    if fallback is not None and not falls_back_from(
                        previous,
                        getattr(_resolution, "execution_key", None)
                        or _resolution.provider,
                        _resolution.model,
                    ):
                        # The new chain follows a failed call that bore no
                        # response, to another target (TASK-42525). Like a
                        # retry, it may append nothing (checked below).
                        raise ValueError("trace_tool_chain_unavailable")
                    if previous.state is TraceCallState.ERROR and (
                        previous.outcome != TraceCallState.ERROR.value
                        or previous.settled_at is None
                    ):
                        raise ValueError("trace_tool_chain_unavailable")
                if resent_tool_loop:
                    # The resend repeats the segment's latest call: a settled
                    # failed tool-loop call of this turn, on the same surface.
                    latest_boundary = (
                        None
                        if segment_id is None
                        else self.repository.get_latest_call_boundary(
                            cursor, segment_id
                        )
                    )
                    streamed = (
                        None
                        if latest_boundary is None
                        else self.repository.get_call(cursor, latest_boundary.call_id)
                    )
                    tail = (
                        None
                        if segment_id is None
                        else self.repository.get_surface_tail(cursor, segment_id)
                    )
                    if (
                        streamed is None
                        or owner is None
                        or tail is None
                        or streamed.route_identity
                        != ConsoleRequestRoute.TOOL_LOOP.value
                        or streamed.state is not TraceCallState.ERROR
                        or streamed.outcome != TraceCallState.ERROR.value
                        or streamed.settled_at is None
                        or (streamed.owner_id, streamed.turn_id, streamed.policy_id)
                        != (owner.owner_id, turn_id, policy.policy_id)
                        or streamed.surface_node_id != tail.node_id
                    ):
                        raise ValueError("trace_tool_chain_unavailable")
                if owner is None:
                    segment = self.repository.create_segment(cursor)
                    owner = self.repository.attach_owner(
                        cursor,
                        conversation_id=conversation_id,
                        root_segment_id=segment.segment_id,
                    )
                    segment_id = owner.root_segment_id
                self.repository.ensure_policy(cursor, policy)
                continuation_values = tuple(
                    _checkpoint_semantic_value(group.checkpoint)
                    for group in request.continuation_groups
                )
                custody = request.live_native_custody
                live_ordinal = None
                if custody is not None:
                    if (
                        type(custody) is not LiveNativeContinuationCustody
                        or not tool_loop
                    ):
                        raise ValueError("live_native_custody")
                    custody.validate(cursor, custody)
                    matching_groups = [
                        index
                        for index, group in enumerate(request.continuation_groups)
                        if group.owner_message_id == custody.owner_message_id
                        and group.checkpoint == custody.checkpoint
                    ]
                    if len(matching_groups) != 1:
                        raise ValueError("live_native_owner")
                    live_ordinal = matching_groups[0]
                    parse_provider_continuation_json(continuation_values[live_ordinal])
                    validate_continuation_restore(
                        custody.checkpoint,
                        ContinuationRestoreTarget(
                            provider=getattr(_resolution, "execution_key", None)
                            or _resolution.provider,
                            protocol=_resolution.continuation_protocol,
                            model=_resolution.model,
                            api_base_url=_resolution.base_url,
                            selected_provider=getattr(
                                _resolution, "selected_provider", None
                            )
                            or _resolution.provider,
                        ),
                    )
                completed_tool_turn = None
                # ADR-337 amendment 2026-11-26 (TASK-42560): after an action's
                # run, its rows are replaced as a rewritten tail instead.
                after_action = (
                    after_action_call(
                        self.service, cursor, segment_id=owner.root_segment_id
                    )
                    if child_turn_revision_id is None
                    and not first_action_call
                    and route_record.route
                    in {ConsoleRequestRoute.AGENT_FIRST, ConsoleRequestRoute.FRESH}
                    else None
                )
                if (
                    child_turn_revision_id is None
                    and not first_action_call
                    and after_action is None
                    and route_record.route
                    in {ConsoleRequestRoute.AGENT_FIRST, ConsoleRequestRoute.FRESH}
                    and active_descriptor_index >= 1
                    and current_turn_source_revision_id(
                        provenance.messages_payload[active_descriptor_index]
                    )
                    == current_revision_id
                ):
                    latest = self.repository.get_latest_sent_call_boundary(
                        cursor, owner.root_segment_id
                    )
                    terminal = (
                        None
                        if latest is None or latest.call_id is None
                        else self.repository.get_call(cursor, latest.call_id)
                    )
                    # run_chains follows a llama.cpp resend to the call it
                    # resent: the finished turn's run is that call's.
                    origin = (
                        None
                        if terminal is None
                        else run_chains(self.repository, cursor, terminal.run_id)[0]
                    )
                    if terminal is not None and origin is not None:
                        source_revision_id = None
                        origin_head = self.service._call_message_tail(cursor, origin)
                        if origin_head is not None and origin_head.component_kind in {
                            "active_request",
                            "prompt_mixins",
                        }:
                            source_row = cursor.execute(
                                "SELECT semantic_revision_id FROM console_trace_events "
                                "WHERE call_id = ? AND event_type = 'call_boundary'",
                                (origin.call_id,),
                            ).fetchall()
                            if len(source_row) == 1:
                                source_revision_id = source_row[0][0]
                        preceding = provenance.messages_payload[
                            active_descriptor_index - 1
                        ]
                        preceding_id = saved_response_source_revision_id(preceding)
                        preceding_revision = (
                            self.repository.get_semantic_revision(cursor, preceding_id)
                            if preceding_id is not None
                            else None
                        )
                        assistant_revision_id = (
                            preceding_revision.revision_id
                            if preceding_revision is not None
                            and preceding_revision.normalized_role == "assistant"
                            else None
                        )
                        replay_row_count = 0
                        for descriptor in reversed(
                            provenance.messages_payload[: active_descriptor_index - 1]
                        ):
                            if (
                                assistant_revision_id is None
                                or completed_replay_source_revision_id(descriptor)
                                != assistant_revision_id
                            ):
                                break
                            replay_row_count += 1
                        discarded_assistant_id, discarded_followups = (
                            self.service.discarded_turn_chain(
                                cursor,
                                conversation_id=conversation_id,
                                previous_turn_id=origin.turn_id,
                                current_turn_id=turn_id,
                                preceding_descriptors=provenance.messages_payload[
                                    :active_descriptor_index
                                ],
                            )
                            if assistant_revision_id is None
                            else (None, ())
                        )
                        closed_assistant_id, closed_followups = (
                            self.service.closed_turn_chain(
                                cursor,
                                conversation_id=conversation_id,
                                previous_turn_id=origin.turn_id,
                                current_turn_id=turn_id,
                                preceding_descriptors=provenance.messages_payload[
                                    :active_descriptor_index
                                ],
                            )
                            if discarded_assistant_id is None
                            else (None, ())
                        )
                        if closed_assistant_id is not None:
                            # A later untraced answer belongs to its own saved
                            # turn, never to the older captured tool response.
                            assistant_revision_id = None
                        if (
                            assistant_revision_id is not None
                            # Restoring the source alone proves only a turn
                            # that failed or stopped (2026-09-08): a complete
                            # one whose reply is gone goes to the rewritten
                            # tail (TASK-33621.241).
                            or source_revision_id is not None
                            and terminal.state is not TraceCallState.COMPLETE
                            or discarded_assistant_id is not None
                            or closed_assistant_id is not None
                        ):
                            completed_tool_turn = CompletedToolTurnWitness(
                                origin.call_id,
                                terminal.call_id,
                                assistant_revision_id,
                                current_revision_id,
                                replay_row_count=replay_row_count,
                                source_revision_id=source_revision_id,
                                replacement_attempt_id=(
                                    self.service.operational_replacement_attempt(
                                        cursor,
                                        conversation_id=conversation_id,
                                        source_user_id=origin.turn_id,
                                        origin_call_id=origin.call_id,
                                        current_user_id=turn_id,
                                        assistant_revision_id=assistant_revision_id,
                                    )
                                    if source_revision_id is not None
                                    and assistant_revision_id is not None
                                    else None
                                ),
                                discarded_assistant_message_id=discarded_assistant_id,
                                discarded_followups=discarded_followups,
                                closed_assistant_message_id=closed_assistant_id,
                                closed_followups=closed_followups,
                                project_context_count=(
                                    len(provenance.messages_payload)
                                    - active_descriptor_index
                                    - 1
                                    if skipped_project_context
                                    or self.service.has_completed_project_context(
                                        cursor,
                                        segment_id=owner.root_segment_id,
                                        terminal_surface_id=terminal.surface_node_id,
                                    )
                                    else None
                                ),
                            )
                plan = functools.partial(
                    self.service.prepare_current_surface_delta,
                    cursor,
                    owner_id=owner.owner_id,
                    segment_id=segment_id,
                    route_identity=route_identity,
                    preparation_identity=preparation_identity,
                    provenance=provenance,
                    values=tuple(request.messages_payload) + continuation_values,
                    fork=route_record.fork,
                )
                first = functools.partial(
                    plan,
                    completed_tool_turn=completed_tool_turn,
                    live_native_custody=custody,
                    live_native_ordinal=live_ordinal,
                    live_native_previous_call_id=(
                        previous.call_id if tool_loop else None
                    ),
                    current_turn_id=turn_id,
                    current_policy_id=policy.policy_id,
                    known_credentials=(getattr(_resolution, "api_key", None) or "",),
                    fallback_parent=fallback,
                    action_user_index=(
                        active_descriptor_index if first_action_call else None
                    ),
                    after_action=after_action,
                    retry=(first_action_call and action is ConsoleRequestRoute.RETRY),
                )
                # ADR-337 amendment 2026-11-30 (owner decision): once the
                # existing proofs refuse, a turn whose last call's delivery is
                # unknown, or that was answered without capture, may be
                # re-recorded. The re-recording plan repeats every other check.
                # Only a send's first call: planned as a send, an action's call
                # would skip its own rules (Retry's one link and run set).
                may_rerecord = (
                    after_action is None
                    and not first_action_call
                    and segment_id == owner.root_segment_id
                    and route_record.route
                    in {ConsoleRequestRoute.AGENT_FIRST, ConsoleRequestRoute.FRESH}
                )
                deferred: list = []
                try:
                    admission, surface_boundary = first(
                        deferred_refusals=deferred if may_rerecord else None
                    )
                except ValueError as exc:
                    own: list = []
                    try:
                        rerecord = (
                            after_action_call(
                                self.service,
                                cursor,
                                segment_id=segment_id,
                                rerecord=True,
                            )
                            if may_rerecord
                            and (exc.args or (None,))[0]
                            in _REFUSALS_A_RERECORD_MAY_LIFT
                            else None
                        )
                        if rerecord is None:
                            raise
                        admission, surface_boundary = plan(
                            current_turn_id=turn_id,
                            current_policy_id=policy.policy_id,
                            known_credentials=(
                                getattr(_resolution, "api_key", None) or "",
                            ),
                            after_action=rerecord,
                            deferred_refusals=own,
                        )
                    except BaseException as refused:
                        # No re-record went ahead: one refusal is recorded, the
                        # re-record plan's own if it made one, else the first's.
                        for record in own or deferred:
                            record()
                        if not isinstance(refused, ValueError) or refused.args != (
                            "unsupported_surface_change",
                        ):
                            raise
                        # This refusal precedes reserve_call in this
                        # transaction. A successful rollback proves no
                        # reservation was created; an error while unwinding
                        # remains an unknown failure.
                        raise TraceSurfaceChangeRefused(  # TASK-45922: its kind
                            kind=getattr(refused, "surface_refusal_kind", None),
                            prefix=getattr(refused, "surface_prefix", None),
                        ) from refused
                if (
                    failed_call_retry
                    and admission.fallback_rewrite is None
                    and (
                        admission.descriptors or admission.replacement_range is not None
                    )
                ):
                    # ERROR proves a finished attempt, never authority to add
                    # unobserved tool results or replace its request surface.
                    raise ValueError("trace_tool_chain_unavailable")
                if resent_tool_loop and (
                    admission.descriptors or admission.replacement_range is not None
                ):
                    raise ValueError("trace_tool_chain_unavailable")
                if answer is not None and not admission.descriptors:
                    # TASK-42530: after the resend's reply the run carries that
                    # reply and its tool results; it never repeats the failed
                    # streamed call unchanged.
                    raise ValueError("trace_tool_chain_unavailable")
                if (
                    failed_call_retry
                    and fallback is None
                    and provenance.messages_payload
                    and _is_rendered_system_row(
                        provenance.messages_payload[0], request.messages_payload[0]
                    )
                ):
                    # Rendered system changes deliberately bypass the history
                    # delta for normal tool calls. A failed-attempt retry must
                    # instead match the immediately preceding call's header.
                    header = self.repository.get_request_header(
                        cursor, previous.request_header_id
                    )
                    if header is None:
                        raise ValueError("trace_tool_chain_unavailable")
                    rows = [
                        item
                        for item in header.components
                        if item.component_kind == "rendered_system_row"
                    ]
                    if len(rows) > 1:
                        raise ValueError("trace_tool_chain_unavailable")
                    if rows:
                        key = ("rendered_system", "artifact", rows[0].artifact_id)
                    else:
                        projection = self.service._surface_projection(
                            cursor, segment_id, tail
                        )
                        key = projection.entries[0][1]
                    artifact = (
                        self.repository.get_artifact(cursor, key[2])
                        if key[:2] == ("rendered_system", "artifact")
                        else None
                    )
                    if artifact is None or not self.service._durable_reference_matches(
                        cursor,
                        provenance.messages_payload[0],
                        request.messages_payload[0],
                        key,
                        {key: json.loads(artifact.sanitized_bytes)},
                        owner_id=owner.owner_id,
                        known_credentials=(
                            getattr(_resolution, "api_key", None) or "",
                        ),
                    ):
                        raise ValueError("trace_tool_chain_unavailable")
                reserved = self.repository.reserve_call(
                    cursor,
                    owner_id=owner.owner_id,
                    segment_id=segment_id,
                    turn_id=turn_id,
                    run_id=run_id,
                    call_sequence=call_sequence,
                    idempotency_key=idempotency_key,
                    policy_id=policy.policy_id,
                )
                # Surface identity alone cannot detect a newer run with the
                # same prompt. Record the reservation in the existing ordered
                # ledger, atomically with the call, before provider dispatch.
                event_tail = self.repository.get_event_tail(cursor, segment_id)
                boundary_sequence = 0 if event_tail is None else event_tail.sequence + 1
                if route_redispatches(route_record):
                    # Before the bind below, which reads it (TASK-33621.181).
                    boundary_sequence = record_redispatch(
                        self.repository,
                        cursor,
                        segment_id=segment_id,
                        sequence=boundary_sequence,
                        owner_id=owner.owner_id,
                        turn_id=turn_id,
                        call_id=reserved.call_id,
                    )
                self.repository.append_event(
                    cursor,
                    segment_id=segment_id,
                    sequence=boundary_sequence,
                    event_type="call_boundary",
                    call_id=reserved.call_id,
                    semantic_revision_id=current_revision_id,
                )
                if child_turn_revision_id is None and route_record.route in {
                    ConsoleRequestRoute.FRESH,
                    ConsoleRequestRoute.AGENT_FIRST,
                }:
                    from tldw_chatbook.DB.console_prompt_mixins import (
                        bind_attempt_trace_call,
                    )

                    bind_attempt_trace_call(
                        cursor,
                        conversation_id=conversation_id,
                        user_message_id=turn_id,
                        call_id=reserved.call_id,
                    )
            assert reserved is not None
            return ConsoleTraceCallBoundary(
                service=self.service,
                database=self.database,
                identity=TraceCallIdentity(
                    owner_id=owner.owner_id,
                    segment_id=segment_id,
                    turn_id=turn_id,
                    run_id=run_id,
                    call_sequence=call_sequence,
                    idempotency_key=idempotency_key,
                    policy_id=policy.policy_id,
                ),
                admission=admission,
                occurred_at_factory=_utc_now,
                surface_boundary=surface_boundary,
                _reserved=reserved,
                _factory=self,
                _request=request,
                _resolution=_resolution,
                _current_revision_id=current_revision_id,
            )


__all__ = ["ConsoleTraceBoundaryFactory"]
