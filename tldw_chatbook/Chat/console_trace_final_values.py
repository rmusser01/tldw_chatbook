"""Credential-safe verification of final Chatbook-owned provider values."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, cast
if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_trace_continuation import (
        LiveNativeContinuationCustody,
        LiveNativeContinuationWitness,
    )

from tldw_chatbook.Chat.console_project_instructions import (
    canonical_provider_endpoint_identity,
)
from tldw_chatbook.Chat.console_prepared_request import freeze_json
from tldw_chatbook.Chat.console_provider_endpoints import (
    CONFIG_READING_LOCAL_EXECUTION_KEYS,
    adapter_api_base_url,
    meaningful_adapter_base_url,
    scoped_adapter_base_url,
)
from tldw_chatbook.Chat.console_trace_provenance import (
    DerivedTraceProvenance,
    ForkSkillTurn,
    OmittedTraceProvenance,
    ProviderArtifactTraceProvenance,
    ProviderRequestProvenance,
    RequestRouteTraceProvenance,
    SavedRevisionTraceProvenance,
    TraceOmissionReason,
    TraceProvenance,
    TraceProvenanceSource,
    TraceTransformKind,
    current_turn_source_revision_id,
    completed_replay_source_revision_id,
    is_turn_context_descriptor,
    saved_response_source_revision_id,
)
from tldw_chatbook.Chat.console_trace_redaction import (
    CredentialSanitizationResult,
    CredentialSanitizer,
)
from tldw_chatbook.Chat.console_trace_models import (
    MAX_SURFACE_REPLACEMENT_CHAIN_LINKS,
    MAX_SURFACE_REPLACEMENT_SPAN,
    SemanticRevisionRef,
    _validate_stable_opaque_id,
    new_opaque_id,
)
from tldw_chatbook.Provider_Contract.provider_continuation import (
    ProviderContinuationCheckpoint,
    dump_provider_continuation_json,
)


from tldw_chatbook.provider_registry import ENGINE_RECORDS

_ENGINE_EXECUTION_KEYS = frozenset(record.key for record in ENGINE_RECORDS)
_SURFACE_VERIFICATION_ISSUER = object()


class FinalValueIntent(str, Enum):
    """Durable intent for one verified semantic value."""

    REVISION_REFERENCE = "revision_reference"
    PROVIDER_ARTIFACT = "provider_artifact"
    STRUCTURAL_VALUE = "structural_value"
    OMITTED = "omitted"


class ProviderCredentialSource(str, Enum):
    """Bounded credential-decision provenance; never a credential value."""

    RESOLVED_PRESENT = "resolved_present"
    EXPLICIT_KEYLESS = "explicit_keyless"
    NOT_SUPPLIED = "not_supplied"


@dataclass(frozen=True, slots=True)
class FinalValueBinding:
    """One final semantic component and its content ownership intent."""

    name: str
    value: object = field(repr=False)
    intents: tuple[FinalValueIntent, ...]
    provenance: tuple[TraceProvenance, ...] = field(default=(), repr=False)
    redacted: bool = False


@dataclass(frozen=True, slots=True)
class ProviderOverlayProvenance:
    """Bounded Chatbook-owned provider transform/default annotation."""

    kind: str
    source: str


@dataclass(frozen=True, slots=True, weakref_slot=True)
class ProviderRequestShadowBundle:
    """Verified sanitized shadow values, or one content-free omission."""

    available: bool
    components: tuple[FinalValueBinding, ...] = field(default=(), repr=False)
    handler_components: tuple[FinalValueBinding, ...] = field(default=(), repr=False)
    literal_payload: object | None = field(default=None, repr=False)
    system_components: tuple[object, ...] = field(default=(), repr=False)
    system_leaf_components: tuple[object, ...] = field(default=(), repr=False)
    endpoint_identity: str | None = field(default=None, repr=False)
    overlays: tuple[ProviderOverlayProvenance, ...] = ()
    credential_source: ProviderCredentialSource = ProviderCredentialSource.NOT_SUPPLIED
    omission_reason: TraceOmissionReason | None = None
    redacted: bool = False
    preparation_identity: str | None = field(default=None, repr=False)
    surface_boundary: object | None = field(default=None, repr=False)

    @property
    def boundary_kwargs(self) -> dict[str, object]:
        return {item.name: _thaw(item.value) for item in self.components}

    @property
    def handler_kwargs(self) -> dict[str, object]:
        return {item.name: _thaw(item.value) for item in self.handler_components}

    @property
    def literal_payload_value(self) -> object | None:
        """Return a detached mutable copy for a later persistence consumer."""

        return _thaw(self.literal_payload)

    def as_content_free_record(self) -> dict[str, object]:
        """Return the only safe durable shape for an unavailable bundle."""

        if self.available:
            raise ValueError("available provider shadow is content-bearing")
        return {
            "available": False,
            "omission_reason": (
                self.omission_reason.value if self.omission_reason is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class VerifiedSurfaceDeltaItem:
    """One newly admitted structural slot; provider bytes stay in the bundle."""

    component_name: str
    ordinal: int
    provenance: TraceProvenance = field(repr=False)

    def __post_init__(self) -> None:
        if (
            self.component_name
            not in {
                "messages_payload",
                "provider_continuations",
                "omission",
            }
            or type(self.ordinal) is not int
            or self.ordinal < 0
        ):
            raise ValueError("surface_delta_item")


@dataclass(frozen=True, slots=True)
class SurfaceReplacementLink:
    """One link of a chained replacement: a range of at most 256 sequences.

    ADR-337 amendment 2026-11-06 (TASK-38298). A rewritten tail wider than one
    replacement is stored as one placeholder link per range, then a final link
    that replaces the placeholders with the first new row.
    """

    start_node_id: str
    end_node_id: str
    start_sequence: int
    end_sequence: int

    def __post_init__(self) -> None:
        if (
            not self.start_node_id
            or not self.end_node_id
            or type(self.start_sequence) is not int
            or type(self.end_sequence) is not int
            or not 0 <= self.start_sequence <= self.end_sequence
            or self.end_sequence - self.start_sequence >= MAX_SURFACE_REPLACEMENT_SPAN
        ):
            raise ValueError("surface_replacement_link")


def validate_replacement_chain(
    range_: VerifiedSurfaceReplacement | VerifiedSurfaceReplacementRange,
) -> None:
    """Check that a chain covers its range in order, two to 256 links.

    Args:
        range_: A replacement or replacement range carrying ``chain``.

    Raises:
        ValueError: ``surface_replacement_chain`` if the chain is malformed.
    """
    chain = range_.chain
    if chain == ():
        return
    if (
        type(chain) is not tuple
        or not 2 <= len(chain) <= MAX_SURFACE_REPLACEMENT_CHAIN_LINKS
        or any(type(link) is not SurfaceReplacementLink for link in chain)
        or any(
            later.start_sequence <= earlier.end_sequence
            for earlier, later in zip(chain, chain[1:], strict=False)
        )
        or (chain[0].start_node_id, chain[0].start_sequence)
        != (range_.start_node_id, range_.start_sequence)
        or (chain[-1].end_node_id, chain[-1].end_sequence)
        != (range_.end_node_id, range_.end_sequence)
    ):
        raise ValueError("surface_replacement_chain")


@dataclass(frozen=True, slots=True)
class VerifiedSurfaceReplacement:
    """One bounded replacement whose structural slot is carried by the delta.

    A non-empty ``chain`` stores the range as placeholder links (ADR-337
    amendment 2026-11-06); the range then spans all of them.
    """

    predecessor_head_id: str
    start_node_id: str
    end_node_id: str
    start_sequence: int
    end_sequence: int
    current_ordinal: int
    item: VerifiedSurfaceDeltaItem = field(repr=False)
    chain: tuple[SurfaceReplacementLink, ...] = ()

    def __post_init__(self) -> None:
        validate_replacement_chain(self)


@dataclass(frozen=True, slots=True)
class VerifiedSurfaceReplacementRange:
    """Content-free range selected by preparation for one replacement.

    A non-empty ``chain`` holds the links of a range wider than one
    replacement (ADR-337 amendment 2026-11-06); only a rewritten tail has one.
    """

    predecessor_head_id: str
    start_node_id: str
    end_node_id: str
    start_sequence: int
    end_sequence: int
    current_ordinal: int = 0
    component_name: str = "messages_payload"
    component_ordinal: int | None = None
    chain: tuple[SurfaceReplacementLink, ...] = ()

    def __post_init__(self) -> None:
        validate_replacement_chain(self)
        if (
            self.component_name not in {"messages_payload", "provider_continuations"}
            or type(self.current_ordinal) is not int
            or self.current_ordinal < 0
            or (
                self.component_ordinal is not None
                and (
                    type(self.component_ordinal) is not int
                    or self.component_ordinal < 0
                )
            )
        ):
            raise ValueError("surface_replacement_range")


@dataclass(frozen=True, slots=True)
class CompletedToolTurnWitness:
    """Durable source, response or closure evidence for a bounded turn range.

    Args:
        origin_call_id: First call of the prior run whose surface is replaced.
        terminal_call_id: Latest call providing the prior run's terminal or
            response-bearing evidence.
        assistant_revision_id: Exact saved assistant revision, or None for a
            source-only or closed unanswered turn.
        user_revision_id: Exact saved revision of the current user turn.
        source_revision_id: Prior user revision pinned by the origin call for
            restoring a transformed source, or None when restoration is absent.
        project_context_count: Number of current project-context descriptors.
            None preserves the tool/source-only transition; zero explicitly
            renews a project turn with no current project context.
        discarded_assistant_message_id: Exact discarded assistant message owned
            by the original prior user, or None when no discard proof is used.
            Supplies ownership evidence only, never response text.
        discarded_followups: Oldest-to-newest tuple of (saved user revision ID,
            discarded assistant message ID) pairs for intervening failed sends.
            Empty when there are no intervening users. The original prior user
            also occupies the MAX_SURFACE_REPLACEMENT_SPAN lookup window, so
            fewer than that many pairs are allowed.
        closed_assistant_message_id: Original discarded or failed-empty owner
            for a closed chain, mutually exclusive with the legacy discard proof.
        closed_followups: Oldest-to-newest (user revision, assistant message,
            optional complete assistant revision) triples for untraced turns.

    Raises:
        ValueError: If a call ID is not a canonical UUIDv4/v5 string or another
            ID is not a canonical UUIDv4 string; source, response
            or closure evidence is missing or conflicting; discard/closed
            followups have invalid pair/triple shapes, reach the lookup bound
            or lack their corresponding original owner;
            or project_context_count is neither None nor an integer (excluding
            bool) from zero through MAX_SURFACE_REPLACEMENT_SPAN.
    """

    origin_call_id: str
    terminal_call_id: str
    assistant_revision_id: str | None
    user_revision_id: str
    source_revision_id: str | None = None
    replacement_attempt_id: str | None = field(default=None, kw_only=True)
    # None preserves the tool/source-only transition. Zero explicitly renews a
    # project turn whose next request no longer contains project context.
    project_context_count: int | None = field(default=None, kw_only=True)
    # Rechecked against durable message ownership; never supplies response text.
    discarded_assistant_message_id: str | None = field(default=None, kw_only=True)
    discarded_followups: tuple[tuple[str, str], ...] = field(default=(), kw_only=True)
    closed_assistant_message_id: str | None = field(default=None, kw_only=True)
    closed_followups: tuple[tuple[str, str, str | None], ...] = field(
        default=(), kw_only=True
    )

    replay_row_count: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        if (
            type(self.replay_row_count) is not int
            or not 0 <= self.replay_row_count < MAX_SURFACE_REPLACEMENT_SPAN
            or self.replay_row_count
            and self.assistant_revision_id is None
        ):
            raise ValueError("completed_replay_count")
        # TASK-33621.159: call ids are ledger ids, random (typed sends) or
        # derived from the promotion id (UUIDv5, a promoted voice call). The
        # witness only looks them up; revision ids below stay UUIDv4.
        _validate_stable_opaque_id(self.origin_call_id, "origin_call_id")
        _validate_stable_opaque_id(self.terminal_call_id, "terminal_call_id")
        SemanticRevisionRef(self.user_revision_id)
        if self.replacement_attempt_id is not None and (
            type(self.replacement_attempt_id) is not str
            or not self.replacement_attempt_id
            or self.source_revision_id is None
            or self.assistant_revision_id is None
        ):
            raise ValueError("completed_turn_replacement_attempt")
        if self.source_revision_id is not None:
            SemanticRevisionRef(self.source_revision_id)
        if self.assistant_revision_id is not None:
            SemanticRevisionRef(self.assistant_revision_id)
        elif (
            self.source_revision_id is None
            and self.discarded_assistant_message_id is None
            and self.closed_assistant_message_id is None
        ):
            raise ValueError("completed_turn_source")
        if self.discarded_assistant_message_id is not None:
            SemanticRevisionRef(self.discarded_assistant_message_id)
            if self.assistant_revision_id is not None:
                raise ValueError("completed_turn_discard_owner")
        if (
            type(self.discarded_followups) is not tuple
            # The bounded lookup window also includes the original user.
            or len(self.discarded_followups) >= MAX_SURFACE_REPLACEMENT_SPAN
            or (
                self.discarded_followups and self.discarded_assistant_message_id is None
            )
        ):
            raise ValueError("completed_turn_discard_chain")
        for pair in self.discarded_followups:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("completed_turn_discard_chain")
            for identity in pair:
                SemanticRevisionRef(identity)
        if self.closed_assistant_message_id is not None:
            SemanticRevisionRef(self.closed_assistant_message_id)
            if (
                self.assistant_revision_id is not None
                or self.discarded_assistant_message_id is not None
            ):
                raise ValueError("completed_turn_closed_owner")
        if (
            type(self.closed_followups) is not tuple
            or len(self.closed_followups) >= MAX_SURFACE_REPLACEMENT_SPAN
            or self.closed_followups
            and self.closed_assistant_message_id is None
        ):
            raise ValueError("completed_turn_closed_chain")
        for turn in self.closed_followups:
            if type(turn) is not tuple or len(turn) != 3:
                raise ValueError("completed_turn_closed_chain")
            SemanticRevisionRef(turn[0])
            SemanticRevisionRef(turn[1])
            if turn[2] is not None:
                SemanticRevisionRef(turn[2])
        if (
            sum(1 + int(turn[2] is not None) for turn in self.closed_followups)
            >= MAX_SURFACE_REPLACEMENT_SPAN
        ):
            raise ValueError("completed_turn_closed_chain")
        if self.project_context_count is not None and (
            type(self.project_context_count) is not int
            or not 0 <= self.project_context_count <= MAX_SURFACE_REPLACEMENT_SPAN
        ):
            raise ValueError("completed_project_context_count")

    @property
    def descriptor_count(self) -> int:
        """Count the proven source/response/user range and current context."""
        return (
            1
            + int(self.assistant_revision_id is not None)
            + self.replay_row_count
            + int(self.replay_row_count > 0)
            + int(self.source_revision_id is not None)
            + len(self.discarded_followups)
            + sum(1 + int(turn[2] is not None) for turn in self.closed_followups)
            + (self.project_context_count or 0)
        )

    def matches_start_sequence(self, start_sequence: int, origin_sequence: int) -> bool:
        """Match the replacement start; durable ownership still needs validation."""
        if self.source_revision_id is not None:
            return start_sequence == origin_sequence
        if self.project_context_count is not None:
            return start_sequence <= origin_sequence + 1
        return start_sequence == origin_sequence + 1

    def matches_descriptors(self, descriptors: tuple[TraceProvenance, ...]) -> bool:
        """Match exact saved owners followed only by declared project context."""
        if self.replay_row_count:
            attachment = descriptors[-1] if descriptors else None
            if (
                type(attachment) is not DerivedTraceProvenance
                or attachment.transform
                is not TraceTransformKind.CONTINUATION_ATTACHMENT
                or attachment.inputs
                != (SavedRevisionTraceProvenance(self.assistant_revision_id),)
            ):
                return False
            descriptors = descriptors[:-1]
        source_prefix = (
            ()
            if self.source_revision_id is None
            else (SavedRevisionTraceProvenance(self.source_revision_id),)
        )
        source_prefix += tuple(
            SavedRevisionTraceProvenance(revision_id)
            for revision_id, _assistant_id in self.discarded_followups
        )
        source_prefix += tuple(
            SavedRevisionTraceProvenance(revision_id)
            for user_id, _assistant_id, response_id in self.closed_followups
            for revision_id in (user_id, response_id)
            if revision_id is not None
        )
        user_index = (
            len(source_prefix)
            + self.replay_row_count
            + int(self.assistant_revision_id is not None)
        )
        return (
            len(descriptors) == self.descriptor_count - int(self.replay_row_count > 0)
            and descriptors[: len(source_prefix)] == source_prefix
            and all(
                completed_replay_source_revision_id(item) == self.assistant_revision_id
                for item in descriptors[
                    len(source_prefix) : len(source_prefix) + self.replay_row_count
                ]
            )
            and (
                self.assistant_revision_id is None
                or saved_response_source_revision_id(descriptors[user_index - 1])
                == self.assistant_revision_id
            )
            and current_turn_source_revision_id(descriptors[user_index])
            == self.user_revision_id
            # Project context or a run hook's context (ADR-337 amendment
            # 2026-11-30): each is the current turn's own trailing row.
            and all(
                is_turn_context_descriptor(item)
                for item in descriptors[user_index + 1 :]
            )
        )


def is_image_row(descriptor: TraceProvenance) -> bool:
    """Whether a history row may be a saved generated image's text.

    Provider history sends an image result as its text only, a provider
    artifact of the request; ``saved_image_messages`` proves its message
    (ADR-337 amendment 2026-11-30, owner decision 10; TASK-33621.215).
    """
    return (
        type(descriptor) is ProviderArtifactTraceProvenance
        and descriptor.source is TraceProvenanceSource.ACTIVE_REQUEST
    )


def rewritten_history_revision_id(descriptor: TraceProvenance) -> str | None:
    """Return the saved owner of one history row a rewritten tail may carry.

    Args:
        descriptor: Incoming provider-order descriptor before the current user.

    Returns:
        The exact saved revision of a plain saved row, or of a saved response
        replayed with its typed thinking. None for every other shape.
    """
    if type(descriptor) is SavedRevisionTraceProvenance:
        return descriptor.revision_id
    return saved_response_source_revision_id(descriptor)


@dataclass(frozen=True, slots=True)
class RewrittenTailWitness:
    """Saved-branch evidence for replacing a rewritten surface tail.

    ADR-337 amendment 2026-10-27 (TASK-33621.29, TASK-33621.7). Compact now and
    Edit & resend change the provider-visible history without a captured call
    that records the change. The next FRESH or AGENT_FIRST send may replace the
    recorded surface's whole tail with the current branch's saved rows, ending
    at the current user. Every row is rechecked against durable messages.

    Args:
        history: Oldest-to-newest saved history descriptors before the current
            user. Each row's message is the direct parent of the next one.
        user_revision_id: Exact saved revision of the current user turn.
        anchor_message_id: Saved message that parents the oldest replacement
            row: the last retained saved row, the active conversation memory's
            boundary, or None when the oldest row starts the conversation.
        memory_anchor: True when ``anchor_message_id`` is the boundary of an
            active conversation memory, which replaced every older row.
        reply: Saved replies after the current user, each a direct child of
            the row before it; only a Continue's call carries them (ADR-337
            amendment 2026-11-26, TASK-42560).
        instruction: A Continue's provider-only instruction after ``reply``.
        project_context_count: Project-context rows that end the range, under
            the call's frozen policy. Only an action's call, or the send
            after an action's run, carries them.
        after_call_id: For the send after an action's run, the run's latest
            call; its rows after the re-recorded user are the range.
        unanswered_anchor: True when ``anchor_message_id`` is a reply the
            request skips (failed, or holding nothing) whose parent is the
            last retained row (2026-11-27; any tail since owner decision 15
            of 2026-12-03).
        after_rerecord: The send re-records a turn whose last call's
            delivery is unknown or that was answered without capture
            (ADR-337 amendment 2026-11-30); ``after_call_id`` is that call.
        kept_image_ids: The saved generated images whose rows end the kept
            rows, oldest first; binding proves them again (TASK-33621.215).
        kept_anchor_id: The last kept saved row's message, which the oldest
            kept image hangs off; set exactly when ``kept_image_ids`` is.
        skipped_reply_id: For the send after an action's run that bore
            nothing, the run's failed, empty reply between its restored user
            (the one history row) and the current user, which hangs off it;
            the request skips it (ADR-337 amendment 2026-11-26).
        fork: The app's declaration that this turn's fork skill left the
            history out: the user and the turn's own context rows replace the
            whole message tail, and nothing says what the user hangs off
            (ADR-337 fork amendment, TASK-49610).
        after_fork: The recorded surface is a turn sent without its earlier
            history (a captured fork skill's, above all), so this message
            records the whole chat again: only it may carry more than
            MAX_SURFACE_REPLACEMENT_SPAN rows (same amendment).

    Raises:
        ValueError: If an identity is not a canonical UUIDv4 string, a history
            row has no saved owner, the range reaches the replacement bound, or
            a memory anchor names no message.
    """

    history: tuple[TraceProvenance, ...]
    user_revision_id: str
    anchor_message_id: str | None = None
    memory_anchor: bool = False
    reply: tuple[TraceProvenance, ...] = field(default=(), kw_only=True)
    instruction: TraceProvenance | None = field(default=None, kw_only=True)
    project_context_count: int = field(default=0, kw_only=True)
    after_call_id: str | None = field(default=None, kw_only=True)
    unanswered_anchor: bool = field(default=False, kw_only=True)
    skipped_reply_id: str | None = field(default=None, kw_only=True)
    after_rerecord: bool = field(default=False, kw_only=True)
    kept_image_ids: tuple[str, ...] = field(default=(), kw_only=True)
    kept_anchor_id: str | None = field(default=None, kw_only=True)
    fork: ForkSkillTurn | None = field(default=None, kw_only=True)
    after_fork: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        SemanticRevisionRef(self.user_revision_id)
        if self.fork is not None and (
            type(self.fork) is not ForkSkillTurn
            or self.history
            or self.reply
            or self.anchor_message_id is not None
            or self.after_call_id is not None
            or self.skipped_reply_id is not None
            or self.kept_image_ids
            or not self.project_context_count
        ):
            raise ValueError("rewritten_tail_shape")
        if type(self.after_fork) is not bool or (
            self.after_fork
            and (
                self.fork is not None
                or self.instruction is not None
                or self.after_call_id is not None
                or self.kept_image_ids
            )
        ):
            raise ValueError("rewritten_tail_shape")
        if self.anchor_message_id is not None:
            SemanticRevisionRef(self.anchor_message_id)
        if self.skipped_reply_id is not None:
            SemanticRevisionRef(self.skipped_reply_id)
        if self.after_call_id is not None:
            _validate_stable_opaque_id(self.after_call_id, "after_call_id")
        if (
            type(self.history) is not tuple
            or type(self.reply) is not tuple
            or type(self.project_context_count) is not int
            or self.project_context_count < 0
            or (
                self.descriptor_count > MAX_SURFACE_REPLACEMENT_SPAN
                and not self.after_fork
            )
            or any(
                rewritten_history_revision_id(row) is None
                # A saved generated image's row (TASK-33621.215).
                and not (index < len(self.history) and is_image_row(row))
                for index, row in enumerate(self.history + self.reply)
            )
            or bool(self.reply) is not (self.instruction is not None)
            or (
                self.instruction is not None
                and (
                    type(self.instruction) is not ProviderArtifactTraceProvenance
                    or self.instruction.source
                    is not TraceProvenanceSource.ACTIVE_REQUEST
                )
            )
            or (self.after_call_id is not None and self.instruction is not None)
            or type(self.after_rerecord) is not bool
            or (self.after_rerecord and self.after_call_id is None)
            or type(self.unanswered_anchor) is not bool
            or (
                self.unanswered_anchor
                and (self.anchor_message_id is None or self.memory_anchor)
            )
            or type(self.memory_anchor) is not bool
            or (self.memory_anchor and self.anchor_message_id is None)
            or (
                self.skipped_reply_id is not None
                and (
                    # After an action's run: its one restored row. Otherwise
                    # (decision 17, 2026-12-06): any history, whose last row
                    # the skipped reply hangs off.
                    (self.after_call_id is not None and len(self.history) != 1)
                    or (self.after_call_id is None and not self.history)
                    or self.reply
                    # A re-recorded stopped turn after another one: both
                    # stopped replies are empty, and both are skipped.
                    or (self.unanswered_anchor and not self.after_rerecord)
                )
            )
        ):
            raise ValueError("rewritten_tail_shape")

    def kept_start(self, ordinal: int) -> int:
        """Return the first kept row, before ``ordinal``, that binding rechecks.

        The saved generated images' rows, or for a fork skill's turn, and a
        long message after one, every kept row: it may keep only the leading
        system row.
        """
        if self.fork or self.after_fork:
            return 0
        return max(ordinal - len(self.kept_image_ids), 0)

    @property
    def descriptor_count(self) -> int:
        """Count the history, the current user, a reply, and project context."""
        return (
            len(self.history)
            + 1
            + len(self.reply)
            + int(self.instruction is not None)
            + self.project_context_count
        )

    def matches_descriptors(self, descriptors: tuple[TraceProvenance, ...]) -> bool:
        """Match the history, the current user, then the call's own rows."""
        user = len(self.history)
        reply_end = user + 1 + len(self.reply)
        context = reply_end + int(self.instruction is not None)
        return (
            len(descriptors) == self.descriptor_count
            and tuple(descriptors[:user]) == self.history
            and current_turn_source_revision_id(descriptors[user])
            == self.user_revision_id
            and tuple(descriptors[user + 1 : reply_end]) == self.reply
            and (self.instruction is None or descriptors[reply_end] == self.instruction)
            and all(is_turn_context_descriptor(item) for item in descriptors[context:])
        )


@dataclass(frozen=True, slots=True)
class FallbackRewriteWitness:
    """A fallback chain's first call rewriting the run's tail (TASK-42525).

    ADR-337 amendment 2026-11-24 (owner-approved). The call may remove the
    surface's leading rendered-system slot, and may replace the run's tool
    rows at the tail with its own rows in the same places. Every removed row
    is rechecked from the ledger when the call is planned and bound.

    Args:
        failed_call_id: The failed call the new chain follows.
        removed_slot_sequence: The removed leading slot's sequence, or None.
        descriptors: The new tool rows replacing the run's, in order.

    Raises:
        ValueError: If the witness removes nothing.
    """

    failed_call_id: str
    removed_slot_sequence: int | None
    descriptors: tuple[TraceProvenance, ...] = ()

    def __post_init__(self) -> None:
        if (
            not self.failed_call_id
            or type(self.descriptors) is not tuple
            or (
                self.removed_slot_sequence is not None
                and (
                    type(self.removed_slot_sequence) is not int
                    or self.removed_slot_sequence < 0
                )
            )
            or (self.removed_slot_sequence is None and not self.descriptors)
        ):
            raise ValueError("fallback_rewrite_shape")

    @property
    def descriptor_count(self) -> int:
        """Count the new tool rows."""
        return len(self.descriptors)

    def matches_descriptors(self, descriptors: tuple[TraceProvenance, ...]) -> bool:
        """Match the exact new tool rows."""
        return tuple(descriptors) == self.descriptors


#: A direct-path action call may carry its rewritten tail (TASK-42560).
_WITNESS_ROUTES = frozenset(
    {"agent_first", "fresh", "edit", "regenerate", "continue", "retry"}
)


def replacement_descriptor_count(
    completed_tool_turn: CompletedToolTurnWitness | None,
    rewritten_tail: RewrittenTailWitness | None,
    live_native: LiveNativeContinuationWitness | None = None,
    fallback_rewrite: FallbackRewriteWitness | None = None,
) -> int:
    """Return how many descriptors one admitted surface replacement carries."""
    if fallback_rewrite is not None:
        return fallback_rewrite.descriptor_count
    if live_native is not None:
        return live_native.descriptor_count
    if completed_tool_turn is not None:
        return completed_tool_turn.descriptor_count
    if rewritten_tail is not None:
        return rewritten_tail.descriptor_count
    return 1


def _replacement_witness(
    completed_tool_turn: object, rewritten_tail: object
) -> CompletedToolTurnWitness | RewrittenTailWitness | None:
    """Return the one typed witness, each checked against its own field.

    Raises:
        ValueError: ``surface_delta_shape`` if both fields are set or either
            holds anything but its own witness type.
    """
    if completed_tool_turn is not None and rewritten_tail is not None:
        raise ValueError("surface_delta_shape")
    if completed_tool_turn is not None:
        if type(completed_tool_turn) is not CompletedToolTurnWitness:
            raise ValueError("surface_delta_shape")
        return completed_tool_turn
    if rewritten_tail is not None and type(rewritten_tail) is not RewrittenTailWitness:
        raise ValueError("surface_delta_shape")
    return rewritten_tail


@dataclass(frozen=True, slots=True)
class SurfaceDeltaAdmission:
    """Preparation-owned declaration containing only newly admitted descriptors."""

    owner_id: str
    segment_id: str
    predecessor_surface_head_id: str | None
    route_identity: str
    preparation_identity: str = field(repr=False)
    descriptors: tuple[TraceProvenance, ...] = field(repr=False)
    projection_checkpoint: object | None = field(default=None, repr=False)
    replacement_range: VerifiedSurfaceReplacementRange | None = field(
        default=None, repr=False
    )
    completed_tool_turn: CompletedToolTurnWitness | None = field(
        default=None, kw_only=True
    )
    rewritten_tail: RewrittenTailWitness | None = field(default=None, kw_only=True)

    live_native: LiveNativeContinuationWitness | None = field(
        default=None, repr=False, kw_only=True
    )
    live_native_custody: LiveNativeContinuationCustody | None = field(
        default=None, repr=False, kw_only=True
    )
    live_native_ordinal: int | None = field(default=None, kw_only=True)
    fallback_rewrite: FallbackRewriteWitness | None = field(
        default=None, kw_only=True
    )

    def __post_init__(self) -> None:
        if not all(
            (
                self.owner_id,
                self.segment_id,
                self.route_identity,
                self.preparation_identity,
            )
        ):
            raise ValueError("surface_delta_admission")
        if not self.descriptors and self.predecessor_surface_head_id is None:
            raise ValueError("surface_delta_admission")
        if self.fallback_rewrite is not None:
            _validate_fallback_rewrite_shape(
                self.fallback_rewrite,
                route_identity=self.route_identity,
                others=(
                    self.completed_tool_turn,
                    self.rewritten_tail,
                    self.live_native,
                ),
                replacement=self.replacement_range,
                descriptors=self.descriptors,
            )
            return
        if self.live_native is not None:
            from tldw_chatbook.Chat.console_trace_continuation import (
                LiveNativeContinuationWitness,
            )

            witness = self.live_native
            if (
                type(witness) is not LiveNativeContinuationWitness
                or self.completed_tool_turn is not None
                or self.rewritten_tail is not None
                or self.route_identity != "tool_loop"
                or witness.custody is not self.live_native_custody
                or witness.continuation_ordinal != self.live_native_ordinal
                or not 1 <= witness.message_count <= 256
            ):
                raise ValueError("surface_delta_shape")
        witness = _replacement_witness(self.completed_tool_turn, self.rewritten_tail)
        if (
            self.replacement_range is not None
            and self.replacement_range.chain
            and self.rewritten_tail is None
        ):
            raise ValueError("surface_delta_shape")
        if witness is not None:
            if (
                self.replacement_range is None
                or self.replacement_range.component_name != "messages_payload"
                or self.route_identity not in _WITNESS_ROUTES
                or type(witness) is CompletedToolTurnWitness
                and self.route_identity not in {"agent_first", "fresh"}
                or not witness.matches_descriptors(self.descriptors)
            ):
                raise ValueError("surface_delta_shape")
        elif self.live_native is not None:
            if (
                self.replacement_range is None
                or self.replacement_range.component_name != "provider_continuations"
                or len(self.descriptors) != self.live_native.descriptor_count
            ):
                raise ValueError("surface_delta_shape")
        elif self.replacement_range is not None and len(self.descriptors) != 1:
            raise ValueError("surface_delta_shape")


@dataclass(frozen=True, slots=True)
class VerifiedSurfaceDelta:
    """Preparation-bound new surface work; never a copy of prior history."""

    owner_id: str
    segment_id: str
    predecessor_surface_head_id: str | None
    route_identity: str
    preparation_identity: str = field(repr=False)
    child_binding: object | None = field(default=None, repr=False)
    items: tuple[VerifiedSurfaceDeltaItem, ...] = field(default=(), repr=False)
    replacement: VerifiedSurfaceReplacement | None = field(default=None, repr=False)
    completed_tool_turn: CompletedToolTurnWitness | None = field(
        default=None, kw_only=True
    )
    rewritten_tail: RewrittenTailWitness | None = field(default=None, kw_only=True)

    live_native: LiveNativeContinuationWitness | None = field(
        default=None, repr=False, kw_only=True
    )
    live_native_custody: LiveNativeContinuationCustody | None = field(
        default=None, repr=False, kw_only=True
    )
    live_native_ordinal: int | None = field(default=None, kw_only=True)
    fallback_rewrite: FallbackRewriteWitness | None = field(
        default=None, kw_only=True
    )

    def __post_init__(self) -> None:
        if (
            not self.owner_id
            or not self.segment_id
            or not self.route_identity
            or not self.preparation_identity
        ):
            raise ValueError("surface_delta_identity")
        if self.fallback_rewrite is not None:
            _validate_fallback_rewrite_shape(
                self.fallback_rewrite,
                route_identity=self.route_identity,
                others=(
                    self.completed_tool_turn,
                    self.rewritten_tail,
                    self.live_native,
                ),
                replacement=self.replacement,
                descriptors=(
                    ()
                    if self.replacement is None
                    else (self.replacement.item.provenance,)
                    + tuple(item.provenance for item in self.items)
                ),
            )
            if self.replacement is not None and any(
                item.component_name != "messages_payload"
                or item.ordinal != self.replacement.item.ordinal + offset
                for offset, item in enumerate(self.items, 1)
            ):
                raise ValueError("surface_delta_shape")
            if self.replacement is None and self.items:
                raise ValueError("surface_delta_shape")
            return
        if self.live_native is not None:
            from tldw_chatbook.Chat.console_trace_continuation import (
                LiveNativeContinuationWitness,
            )

            witness = self.live_native
            if (
                type(witness) is not LiveNativeContinuationWitness
                or self.completed_tool_turn is not None
                or self.rewritten_tail is not None
                or self.route_identity != "tool_loop"
                or witness.custody is not self.live_native_custody
                or witness.continuation_ordinal != self.live_native_ordinal
                or not 1 <= witness.message_count <= 256
            ):
                raise ValueError("surface_delta_shape")
        witness = _replacement_witness(self.completed_tool_turn, self.rewritten_tail)
        if (
            self.replacement is not None
            and self.replacement.chain
            and self.rewritten_tail is None
        ):
            raise ValueError("surface_delta_shape")
        if witness is not None:
            replay_row_count = (
                witness.replay_row_count
                if type(witness) is CompletedToolTurnWitness
                else 0
            )
            if (
                self.replacement is None
                or len(self.items) != witness.descriptor_count - 1
                or self.route_identity not in _WITNESS_ROUTES
                or type(witness) is CompletedToolTurnWitness
                and self.route_identity not in {"agent_first", "fresh"}
                or self.replacement.item.component_name != "messages_payload"
                or any(
                    item.component_name != "messages_payload"
                    or item.ordinal != self.replacement.item.ordinal + offset
                    for offset, item in enumerate(
                        self.items[:-1] if replay_row_count else self.items, 1
                    )
                )
                or (
                    replay_row_count
                    and self.items[-1].component_name != "provider_continuations"
                )
                or not witness.matches_descriptors(
                    (self.replacement.item.provenance,)
                    + tuple(item.provenance for item in self.items)
                )
            ):
                raise ValueError("surface_delta_shape")
        elif self.live_native is not None:
            if (
                self.replacement is None
                or self.replacement.item.component_name != "provider_continuations"
                or self.replacement.item.ordinal
                != self.live_native.continuation_ordinal
                or len(self.items) != self.live_native.message_count
                or any(
                    item.component_name != "messages_payload"
                    or item.ordinal != self.live_native.message_start + index
                    for index, item in enumerate(self.items)
                )
            ):
                raise ValueError("surface_delta_shape")
        elif self.replacement is not None and self.items:
            raise ValueError("surface_delta_shape")
        if (
            self.replacement is None
            and not self.items
            and self.predecessor_surface_head_id is None
        ):
            raise ValueError("surface_delta_shape")


def build_verified_surface_delta(
    provenance: ProviderRequestProvenance,
    bundle: ProviderRequestShadowBundle,
    *,
    admission: SurfaceDeltaAdmission,
) -> VerifiedSurfaceDelta:
    """Build a delta from a preparation containing only newly admitted values."""

    if bundle.preparation_identity != admission.preparation_identity:
        raise ValueError("surface_delta_identity")
    routes = tuple(
        item
        for item in provenance.metadata
        if type(item) is RequestRouteTraceProvenance
    )
    if len(routes) != 1:
        raise ValueError("request_route_unavailable")
    if routes[0].route.value != admission.route_identity:
        raise ValueError("surface_delta_identity")
    if admission.projection_checkpoint is not None and not bundle.available:
        raise ValueError("surface_prefix_mismatch")
    items: tuple[VerifiedSurfaceDeltaItem, ...]
    if not bundle.available:
        reason = bundle.omission_reason or TraceOmissionReason.SOURCE_UNAVAILABLE
        items = (
            VerifiedSurfaceDeltaItem(
                "omission",
                0,
                OmittedTraceProvenance(
                    source=_surface_omission_source(provenance),
                    reason=reason,
                ),
            ),
        )
    else:
        bindings = {item.name: item for item in bundle.components}
        messages = bindings.get("messages_payload")
        if messages is None or not isinstance(messages.value, tuple):
            raise ValueError("surface_values_unavailable")
        message_projection_delta = getattr(
            provenance.messages_payload, "_console_trace_delta", None
        )
        continuation_projection_delta = getattr(
            provenance.continuations, "_console_trace_delta", None
        )
        projected = (
            admission.projection_checkpoint is not None
            or message_projection_delta is not None
            or continuation_projection_delta is not None
        )
        if (
            projected
            and message_projection_delta is None
            and continuation_projection_delta is None
        ):
            admitted = admission.descriptors
            full_messages = tuple(provenance.messages_payload)
            full_continuations = tuple(provenance.continuations)
            message_delta: tuple[TraceProvenance, ...]
            continuation_delta: tuple[TraceProvenance, ...]
            if admitted and full_messages[-len(admitted) :] == admitted:
                message_delta, continuation_delta = admitted, ()
            elif admitted and full_continuations[-len(admitted) :] == admitted:
                message_delta, continuation_delta = (), admitted
            elif admitted:
                raise ValueError("surface_delta_alignment")
            else:
                message_delta = continuation_delta = ()
        else:
            message_delta = tuple(
                provenance.messages_payload
                if message_projection_delta is None
                else message_projection_delta
            )
            continuation_delta = tuple(
                provenance.continuations
                if continuation_projection_delta is None
                else continuation_projection_delta
            )
        full_messages = provenance.messages_payload
        full_continuations = provenance.continuations
        if not projected:
            descriptors = full_messages + full_continuations
            values = tuple(messages.value)
            continuations = bindings.get("provider_continuations")
            if continuations is not None:
                if not isinstance(continuations.value, tuple):
                    raise ValueError("surface_values_unavailable")
                values += tuple(continuations.value)
            if len(descriptors) != len(values):
                raise ValueError("surface_provenance_mismatch")
            admitted = admission.descriptors
            if admitted == descriptors:
                message_delta, continuation_delta = full_messages, full_continuations
            elif admitted and full_messages[-len(admitted) :] == admitted:
                message_delta, continuation_delta = admitted, ()
            elif admitted and full_continuations[-len(admitted) :] == admitted:
                message_delta, continuation_delta = (), admitted
            elif admitted:
                raise ValueError("surface_delta_alignment")
            else:
                message_delta = continuation_delta = ()
        descriptors = message_delta + continuation_delta
        if descriptors != admission.descriptors:
            raise ValueError("surface_delta_alignment")
        replacement_range = admission.replacement_range
        delta_count = len(admission.descriptors)
        if replacement_range is not None:
            ordinal = replacement_range.current_ordinal
            if (
                delta_count
                != replacement_descriptor_count(
                    admission.completed_tool_turn,
                    admission.rewritten_tail,
                    admission.live_native,
                    admission.fallback_rewrite,
                )
                or ordinal < 0
                or ordinal >= len(full_messages) + len(full_continuations)
            ):
                raise ValueError("surface_delta_alignment")
        if delta_count == 0:
            items = ()
        else:
            message_delta_ordinal = int(
                getattr(
                    full_messages,
                    "_console_trace_delta_ordinal",
                    len(full_messages) - len(message_delta),
                )
            )
            continuation_delta_ordinal = int(
                getattr(
                    full_continuations,
                    "_console_trace_delta_ordinal",
                    len(full_continuations) - len(continuation_delta),
                )
            )
            items = tuple(
                VerifiedSurfaceDeltaItem(
                    "messages_payload",
                    (
                        message_delta_ordinal
                        if projected and replacement_range is not None
                        else len(full_messages) - len(message_delta)
                    )
                    + offset,
                    descriptor,
                )
                for offset, descriptor in enumerate(message_delta)
            ) + tuple(
                VerifiedSurfaceDeltaItem(
                    "provider_continuations",
                    (
                        continuation_delta_ordinal
                        if projected and replacement_range is not None
                        else len(full_continuations) - len(continuation_delta)
                    )
                    + offset,
                    descriptor,
                )
                for offset, descriptor in enumerate(continuation_delta)
            )
    replacement: VerifiedSurfaceReplacement | None = None
    if admission.replacement_range is not None:
        if len(items) != replacement_descriptor_count(
            admission.completed_tool_turn,
            admission.rewritten_tail,
            admission.live_native,
            admission.fallback_rewrite,
        ):
            raise ValueError("surface_delta_shape")
        replacement_range = admission.replacement_range
        if admission.live_native is not None:
            items = (items[-1],) + items[:-1]
        if items[0].component_name != replacement_range.component_name or (
            replacement_range.component_ordinal is not None
            and items[0].ordinal != replacement_range.component_ordinal
        ):
            raise ValueError("surface_delta_alignment")
        replacement = VerifiedSurfaceReplacement(
            predecessor_head_id=replacement_range.predecessor_head_id,
            start_node_id=replacement_range.start_node_id,
            end_node_id=replacement_range.end_node_id,
            start_sequence=replacement_range.start_sequence,
            end_sequence=replacement_range.end_sequence,
            current_ordinal=replacement_range.current_ordinal,
            item=items[0],
            chain=replacement_range.chain,
        )
        items = items[1:]
    child_binding = None
    if bundle.available:
        issuer = bundle.surface_boundary or admission.projection_checkpoint
        extend = getattr(issuer, "_extend_surface_projection", None)
        if not callable(extend):
            raise ValueError("surface_verified_bundle")
        child_binding = extend(
            admission=admission,
            replacement=replacement,
            preparation_identity=bundle.preparation_identity,
            items=((replacement.item,) + items) if replacement is not None else items,
            bundle=bundle,
            surface_boundary_identity=id(bundle.surface_boundary),
            provenance=provenance,
        )
    return VerifiedSurfaceDelta(
        owner_id=admission.owner_id,
        segment_id=admission.segment_id,
        predecessor_surface_head_id=admission.predecessor_surface_head_id,
        route_identity=routes[0].route.value,
        preparation_identity=bundle.preparation_identity,
        child_binding=child_binding,
        items=items,
        replacement=replacement,
        completed_tool_turn=admission.completed_tool_turn,
        live_native=admission.live_native,
        live_native_custody=admission.live_native_custody,
        live_native_ordinal=admission.live_native_ordinal,
        rewritten_tail=admission.rewritten_tail,
        fallback_rewrite=admission.fallback_rewrite,
    )


def _validate_fallback_rewrite_shape(
    witness: FallbackRewriteWitness,
    *,
    route_identity: str,
    others: tuple[object, ...],
    replacement: VerifiedSurfaceReplacementRange | VerifiedSurfaceReplacement | None,
    descriptors: tuple[TraceProvenance, ...],
) -> None:
    """Refuse a fallback rewrite outside its one shape (ADR-337, 2026-11-24).

    It belongs to a tool-loop call, carries no other witness, and replaces
    the run's tool rows with one unchained message range, or removes only the
    leading slot.
    """
    if (
        type(witness) is not FallbackRewriteWitness
        or route_identity != "tool_loop"
        or any(item is not None for item in others)
        or (replacement is None) != (not witness.descriptors)
        or (
            replacement is not None
            and (
                replacement.chain
                or (
                    replacement.component_name
                    if type(replacement) is VerifiedSurfaceReplacementRange
                    else replacement.item.component_name
                )
                != "messages_payload"
            )
        )
        or not witness.matches_descriptors(descriptors)
    ):
        raise ValueError("surface_delta_shape")


def _surface_omission_source(
    provenance: ProviderRequestProvenance,
) -> TraceProvenanceSource:
    for descriptor in provenance.messages_payload:
        source = getattr(descriptor, "source", None)
        if source is not None:
            return source
    return TraceProvenanceSource.PROVIDER_OVERLAY


_DEFAULT_PROVENANCE_KEYS = (
    "streaming",
    "temp",
    "topp",
    "topk",
    "minp",
    "max_tokens",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "response_format",
    "reasoning_effort",
    "reasoning_summary",
    "verbosity",
    "thinking_effort",
    "thinking_budget_tokens",
    "chat_template_kwargs",
    "prompt_caching",
)


def reconstruct_provider_gateway_kwargs(
    resolution: object,
    request: object,
) -> dict[str, object]:
    """Independently reconstruct the exact generic gateway boundary values."""

    from tldw_chatbook.Chat.console_provider_support import CUSTOM_OPENAI_EXECUTION_KEYS

    execution_key = getattr(resolution, "execution_key")
    base_url = adapter_api_base_url(execution_key, getattr(resolution, "base_url"))
    kwargs: dict[str, object | None] = {
        "api_endpoint": execution_key,
        "system_message": getattr(request, "system_message"),
        "messages_payload": _thaw(getattr(request, "messages_payload")),
        "api_key": getattr(resolution, "api_key"),
        "model": getattr(resolution, "model"),
        "streaming": getattr(resolution, "streaming"),
        "temp": getattr(resolution, "temperature"),
        "topp": getattr(resolution, "top_p"),
        "maxp": getattr(resolution, "top_p"),
        "topk": getattr(resolution, "top_k"),
        "minp": getattr(resolution, "min_p"),
        "max_tokens": getattr(resolution, "max_tokens"),
        "seed": getattr(resolution, "seed"),
        "presence_penalty": getattr(resolution, "presence_penalty"),
        "frequency_penalty": getattr(resolution, "frequency_penalty"),
        "reasoning_effort": getattr(resolution, "reasoning_effort"),
        "reasoning_summary": getattr(resolution, "reasoning_summary"),
        "verbosity": getattr(resolution, "verbosity"),
        "thinking_effort": getattr(resolution, "thinking_effort"),
        "thinking_budget_tokens": getattr(resolution, "thinking_budget_tokens"),
        "tools": _thaw(getattr(request, "tools")) or None,
        "response_format": _thaw(getattr(request, "response_format")),
        "prompt_caching": getattr(resolution, "prompt_caching"),
    }
    from tldw_chatbook.Chat.local_reasoning import (
        reasoning_template_kwargs,
        supports_local_reasoning,
    )

    provider = execution_key or resolution.provider
    template_options = reasoning_template_kwargs(
        provider, getattr(resolution, "reasoning_replay", None)
    )
    if template_options:
        kwargs["chat_template_kwargs"] = template_options
    if getattr(request, "reasoning_prefill", None) is not None:
        kwargs["api_base_url"] = resolution.base_url
        kwargs["api_mode"] = resolution.api_mode or "chat_completions"
    if supports_local_reasoning(provider, resolution.model or ""):
        kwargs["api_base_url"] = base_url
        kwargs["api_key_resolved"] = True
    elif execution_key in {"qwencloud", "deepseek"}:
        kwargs["api_mode"] = getattr(resolution, "api_mode")
        kwargs["api_base_url"] = base_url
    elif execution_key in (_ENGINE_EXECUTION_KEYS - CUSTOM_OPENAI_EXECUTION_KEYS):
        kwargs["api_base_url"] = base_url
    elif execution_key in {"moonshot", "zai"}:
        kwargs.update(
            api_base_url=base_url,
            request_timeout=getattr(resolution, "request_timeout"),
            request_retries=getattr(resolution, "request_retries"),
            request_retry_delay=getattr(resolution, "request_retry_delay"),
        )
        continuations = getattr(request, "continuation_groups")
        if continuations:
            kwargs["provider_continuations"] = [
                group.checkpoint for group in continuations
            ]
    elif execution_key in {
        "anthropic",
        "local_vllm",
        "mistral",
        "mistralai",
        "vllm",
    } | CUSTOM_OPENAI_EXECUTION_KEYS | CONFIG_READING_LOCAL_EXECUTION_KEYS:
        kwargs["api_base_url"] = base_url
        if execution_key in CUSTOM_OPENAI_EXECUTION_KEYS:
            kwargs["api_key_resolved"] = True
    elif execution_key == "openai" and getattr(request, "response_format") is not None:
        kwargs["api_base_url"] = base_url
    else:
        # TASK-2117: mirror the gateway's conditional endpoint pin for the
        # first-party cloud keys -- pinned only when the resolved endpoint
        # differs from the provider's shipped default. The rule lives in
        # ``console_provider_endpoints.meaningful_adapter_base_url`` so this
        # independent reconstruction and the gateway cannot drift.
        pinned_base_url = meaningful_adapter_base_url(execution_key, base_url)
        if pinned_base_url is not None:
            kwargs["api_base_url"] = pinned_base_url
    if scoped_base := scoped_adapter_base_url(execution_key, resolution.base_url):
        kwargs["api_base_url"] = scoped_base
    if execution_key in _ENGINE_EXECUTION_KEYS and request.continuation_groups:
        kwargs["provider_continuations"] = [
            group.checkpoint for group in request.continuation_groups
        ]
    return {name: value for name, value in kwargs.items() if value is not None}


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def verify_provider_request_shadow(
    *,
    actual_kwargs: Mapping[str, object],
    expected_kwargs: Mapping[str, object],
    provenance: ProviderRequestProvenance,
    project_handler_kwargs: Callable[[dict[str, object]], Mapping[str, object]],
    handler_source_names: Mapping[str, str] | None = None,
    known_credentials: tuple[str, ...] = (),
    literal_payload: object | None = None,
    endpoint_identity: str | None = None,
    extra_overlays: tuple[ProviderOverlayProvenance, ...] = (),
    preparation_identity: str | None = None,
    system_component_values: tuple[object, ...] = (),
    surface_boundary: object | None = None,
    omit_ephemeral_endpoint: bool = False,
    provisional_verified_callback: Callable[[ProviderRequestProvenance, ProviderRequestShadowBundle, object], None] | None = None,
) -> ProviderRequestShadowBundle:
    """Sanitize, independently compare, bind, and project final provider values."""

    def unavailable(reason, source, identity):
        bundle = _unavailable(reason, source, identity)
        if provisional_verified_callback is not None:
            provisional_verified_callback(provenance, bundle, _SURFACE_VERIFICATION_ISSUER)
        return bundle

    effective_preparation_identity = preparation_identity or new_opaque_id()
    credential_source = _credential_source(actual_kwargs)
    expected_credential_source = _credential_source(expected_kwargs)
    if surface_boundary is not None:
        verify_raw_surface = getattr(
            surface_boundary, "_verify_raw_surface_values", None
        )
        if not callable(verify_raw_surface) or not verify_raw_surface(
            provenance,
            actual_kwargs,
            _SURFACE_VERIFICATION_ISSUER,
        ):
            return unavailable(
                TraceOmissionReason.ALIGNMENT_MISMATCH,
                credential_source,
                effective_preparation_identity,
            )
    try:
        actual_values = _normalize_provider_continuations(actual_kwargs)
        expected_values = _normalize_provider_continuations(expected_kwargs)
    except Exception:  # noqa: BLE001 - checkpoint context may contain credentials
        return unavailable(
            TraceOmissionReason.SANITIZER_FAILED,
            credential_source,
            effective_preparation_identity,
        )
    if credential_source is not expected_credential_source or not _constant_equal(
        actual_values,
        expected_values,
    ):
        return unavailable(
            TraceOmissionReason.ALIGNMENT_MISMATCH,
            credential_source,
            effective_preparation_identity,
        )
    sanitizer = CredentialSanitizer(known_credentials=known_credentials)
    actual = sanitizer.sanitize(actual_values)
    expected = sanitizer.sanitize(expected_values)
    prepared_surface = None
    if surface_boundary is not None:
        surface_values = getattr(surface_boundary, "_provider_surface_values", None)
        verify_surface = getattr(surface_boundary, "_verify_surface_values", None)
        if not callable(surface_values) or not callable(verify_surface):
            return unavailable(
                TraceOmissionReason.ALIGNMENT_MISMATCH,
                credential_source,
                effective_preparation_identity,
            )
        prepared_surface = sanitizer.sanitize(surface_values())
    literal = (
        sanitizer.sanitize(literal_payload) if literal_payload is not None else None
    )
    system_parts = sanitizer.sanitize(system_component_values)
    if omit_ephemeral_endpoint:
        from tldw_chatbook.Chat.console_endpoint_provenance import (
            EPHEMERAL_SESSION_ENDPOINT_OMITTED,
        )

        canonical_endpoint: str | None = EPHEMERAL_SESSION_ENDPOINT_OMITTED
    elif endpoint_identity is None:
        canonical_endpoint: str | None = None
    else:
        try:
            canonical_endpoint = canonical_provider_endpoint_identity(endpoint_identity)
        except ValueError:
            return unavailable(
                TraceOmissionReason.SANITIZER_FAILED,
                credential_source,
                effective_preparation_identity,
            )
    endpoint = sanitizer.sanitize(canonical_endpoint)
    if (
        not actual.available
        or not expected.available
        or not endpoint.available
        or not system_parts.available
        or (prepared_surface is not None and not prepared_surface.available)
        or not isinstance(system_parts.value, (list, tuple))
        or (literal is not None and not literal.available)
    ):
        return unavailable(
            TraceOmissionReason.SANITIZER_FAILED,
            credential_source,
            effective_preparation_identity,
        )
    if (
        actual.value != expected.value
        or actual.redacted != expected.redacted
        or not isinstance(actual.value, dict)
        or not _descriptors_align(actual.value, literal, provenance)
    ):
        return unavailable(
            TraceOmissionReason.ALIGNMENT_MISMATCH,
            credential_source,
            effective_preparation_identity,
        )
    if prepared_surface is not None:
        actual_surface = {
            "messages_payload": actual.value.get("messages_payload"),
            "provider_continuations": actual.value.get("provider_continuations", []),
        }
        verify_surface = getattr(surface_boundary, "_verify_surface_values")
        if not verify_surface(
            provenance,
            actual_surface,
            prepared_surface.value,
            _SURFACE_VERIFICATION_ISSUER,
        ):
            return unavailable(
                TraceOmissionReason.ALIGNMENT_MISMATCH,
                credential_source,
                effective_preparation_identity,
            )
    provider_system_parts = _verified_provider_system_parts(
        actual.value,
        provenance.system_message,
        tuple(cast(list[object] | tuple[object, ...], system_parts.value)),
        components_supplied=bool(system_component_values),
    )
    if provider_system_parts is None:
        return unavailable(
            TraceOmissionReason.ALIGNMENT_MISMATCH,
            credential_source,
            effective_preparation_identity,
        )
    try:
        raw_projected = project_handler_kwargs(dict(actual.value))
        projected = sanitizer.sanitize(raw_projected)
    except Exception:  # noqa: BLE001 - exception context may contain credentials
        return unavailable(
            TraceOmissionReason.SANITIZER_FAILED,
            credential_source,
            effective_preparation_identity,
        )
    if not projected.available or not isinstance(projected.value, dict):
        return unavailable(
            TraceOmissionReason.SANITIZER_FAILED,
            credential_source,
            effective_preparation_identity,
        )
    component_redactions = _component_redactions(actual_values, sanitizer)
    handler_redactions = _component_redactions(raw_projected, sanitizer)
    if component_redactions is None or handler_redactions is None:
        return unavailable(
            TraceOmissionReason.SANITIZER_FAILED,
            credential_source,
            effective_preparation_identity,
        )
    omitted_component_names = (
        frozenset({"api_base_url"}) if omit_ephemeral_endpoint else frozenset()
    )
    components = tuple(
        _bind_component(
            name,
            freeze_json(value),
            provenance,
            redacted=component_redactions.get(name, False),
        )
        for name, value in actual.value.items()
        if name not in omitted_component_names
    )
    handler_components = tuple(
        FinalValueBinding(
            name=name,
            value=freeze_json(value),
            intents=(FinalValueIntent.STRUCTURAL_VALUE,),
            redacted=(
                handler_redactions.get(name, False)
                or component_redactions.get(
                    (handler_source_names or {}).get(name, ""), False
                )
            ),
        )
        for name, value in projected.value.items()
        if (handler_source_names or {}).get(name, name) not in omitted_component_names
    )
    was_redacted = (
        actual.redacted
        or projected.redacted
        or endpoint.redacted
        or (literal.redacted if literal is not None else False)
        or system_parts.redacted
    )
    redaction_overlay = (
        (ProviderOverlayProvenance("credential_redaction", "mandatory_filter"),)
        if was_redacted
        else ()
    )
    bundle = ProviderRequestShadowBundle(
        available=True,
        components=components,
        handler_components=handler_components,
        literal_payload=(
            freeze_json(literal.value)
            if literal is not None and literal.value is not None
            else None
        ),
        system_components=tuple(freeze_json(value) for value in provider_system_parts),
        system_leaf_components=(
            tuple(
                freeze_json(value)
                for value in cast(Sequence[object], system_parts.value)
            )
            if system_component_values
            else ()
        ),
        endpoint_identity=(endpoint.value if isinstance(endpoint.value, str) else None),
        overlays=(
            *_provider_overlays(actual.value),
            *extra_overlays,
            *(
                (
                    ProviderOverlayProvenance(
                        "ephemeral_endpoint",
                        "session_policy",
                    ),
                )
                if omit_ephemeral_endpoint
                else ()
            ),
            *redaction_overlay,
        ),
        credential_source=credential_source,
        redacted=was_redacted,
        preparation_identity=effective_preparation_identity,
        surface_boundary=surface_boundary,
    )
    bind_bundle = getattr(surface_boundary, "_bind_verified_bundle", None)
    if callable(bind_bundle):
        bind_bundle(provenance, bundle, _SURFACE_VERIFICATION_ISSUER)
    if provisional_verified_callback is not None:
        provisional_verified_callback(provenance, bundle, _SURFACE_VERIFICATION_ISSUER)
    return bundle


def _verified_provider_system_parts(
    values: Mapping[str, object],
    descriptor: TraceProvenance | None,
    parts: tuple[object, ...],
    *,
    components_supplied: bool,
) -> tuple[object, ...] | None:
    """Verify a SINGLE_PREAMBLE decomposition and retain provider-only leaves."""

    if not components_supplied:
        return ()
    system_value = values.get("system_message")
    if not isinstance(system_value, str) or any(
        not isinstance(part, str) for part in parts
    ):
        return None
    if "\n\n".join(cast(tuple[str, ...], parts)) != system_value:
        return None
    provider_mask: list[bool] = []

    def visit(item: TraceProvenance) -> None:
        if type(item) is SavedRevisionTraceProvenance:
            provider_mask.append(False)
        elif type(item) is ProviderArtifactTraceProvenance:
            provider_mask.append(True)
        elif type(item) is OmittedTraceProvenance:
            return
        elif type(item) is DerivedTraceProvenance:
            derived = cast(DerivedTraceProvenance, item)
            for nested in derived.inputs:
                visit(nested)
            if derived.artifact is not None:
                visit(derived.artifact)
        else:
            raise ValueError("system_component_alignment")

    if descriptor is None:
        return None
    visit(descriptor)
    if len(provider_mask) != len(parts):
        return None
    return tuple(
        part for part, provider_only in zip(parts, provider_mask) if provider_only
    )


def _normalize_provider_continuations(
    values: Mapping[str, object],
) -> Mapping[str, object]:
    continuations = values.get("provider_continuations")
    if type(continuations) not in {list, tuple} or not any(
        type(item) is ProviderContinuationCheckpoint
        for item in cast(list[object] | tuple[object, ...], continuations)
    ):
        return values
    continuation_values = cast(list[object] | tuple[object, ...], continuations)
    normalized_items = [
        _checkpoint_semantic_value(item)
        if type(item) is ProviderContinuationCheckpoint
        else item
        for item in continuation_values
    ]
    normalized = dict(values)
    normalized["provider_continuations"] = (
        normalized_items if type(continuations) is list else tuple(normalized_items)
    )
    return normalized


def _checkpoint_semantic_value(
    checkpoint: ProviderContinuationCheckpoint,
) -> object:
    serialized = dump_provider_continuation_json(checkpoint)
    if serialized is None:  # pragma: no cover - exact checkpoint is never absent
        raise ValueError("checkpoint unavailable")
    return json.loads(serialized)


def _constant_equal(
    left: object,
    right: object,
    *,
    active: set[tuple[int, int]] | None = None,
) -> bool:
    """Compare canonical values without hashes, repr, or retained diagnostics."""

    if type(left) is not type(right):
        return False
    pairs = active if active is not None else set()
    pair = (id(left), id(right))
    if pair in pairs:
        return True
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if tuple(left.keys()) != tuple(right.keys()):
            return False
        pairs.add(pair)
        try:
            return all(
                _constant_equal(left[key], right[key], active=pairs) for key in left
            )
        finally:
            pairs.remove(pair)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return False
        pairs.add(pair)
        try:
            return all(
                _constant_equal(left_item, right_item, active=pairs)
                for left_item, right_item in zip(left, right)
            )
        finally:
            pairs.remove(pair)
    try:
        return bool(left == right)
    except Exception:  # noqa: BLE001 - equality context may contain credentials
        return False


def _component_redactions(
    values: Mapping[str, object],
    sanitizer: CredentialSanitizer,
) -> dict[str, bool] | None:
    flags: dict[str, bool] = {}
    for name, value in values.items():
        item = sanitizer.sanitize({name: value})
        if not item.available or not isinstance(item.value, dict):
            return None
        for sanitized_name in item.value:
            flags[sanitized_name] = item.redacted
    return flags


def _unavailable(
    reason: TraceOmissionReason,
    credential_source: ProviderCredentialSource,
    preparation_identity: str,
) -> ProviderRequestShadowBundle:
    return ProviderRequestShadowBundle(
        available=False,
        credential_source=credential_source,
        omission_reason=reason,
        preparation_identity=preparation_identity,
    )


def _credential_source(values: Mapping[str, object]) -> ProviderCredentialSource:
    key = values.get("api_key")
    if isinstance(key, str) and key:
        return ProviderCredentialSource.RESOLVED_PRESENT
    if values.get("api_key_resolved") is True:
        return ProviderCredentialSource.EXPLICIT_KEYLESS
    return ProviderCredentialSource.NOT_SUPPLIED


def _descriptors_align(
    values: Mapping[str, object],
    literal: CredentialSanitizationResult | None,
    provenance: ProviderRequestProvenance,
) -> bool:
    messages = values.get("messages_payload")
    tools = values.get("tools", [])
    continuations = values.get("provider_continuations", [])
    if not isinstance(messages, (list, tuple)) or len(messages) != len(
        provenance.messages_payload
    ):
        return False
    if not isinstance(tools, list) or len(tools) != len(provenance.tools):
        return False
    if not isinstance(continuations, (list, tuple)) or len(continuations) != len(
        provenance.continuations
    ):
        return False
    has_system = "system_message" in values
    if has_system != (provenance.system_message is not None):
        return False
    if literal is not None and literal.available:
        literal_value = literal.value
        if isinstance(literal_value, Mapping) and "messages" in literal_value:
            literal_messages = literal_value["messages"]
            if not isinstance(literal_messages, list) or len(literal_messages) != len(
                provenance.messages
            ):
                return False
    return True


def _bind_component(
    name: str,
    value: object,
    provenance: ProviderRequestProvenance,
    *,
    redacted: bool,
) -> FinalValueBinding:
    descriptors: tuple[TraceProvenance, ...]
    if name == "system_message" and provenance.system_message is not None:
        descriptors = (provenance.system_message,)
    elif name == "messages_payload":
        projection_delta = getattr(
            provenance.messages_payload,
            "_console_trace_delta",
            None,
        )
        descriptors = (
            tuple(projection_delta)
            if projection_delta is not None
            else tuple(provenance.messages_payload)
        )
    elif name == "tools":
        descriptors = provenance.tools
    elif name == "provider_continuations":
        projection_delta = getattr(
            provenance.continuations,
            "_console_trace_delta",
            None,
        )
        descriptors = (
            tuple(projection_delta)
            if projection_delta is not None
            else tuple(provenance.continuations)
        )
    elif name in {"reasoning_effort", "thinking_effort", "thinking_budget_tokens"}:
        descriptors = provenance.thinking
    else:
        descriptors = ()
    intents = tuple(_intent(item) for item in descriptors) or (
        FinalValueIntent.STRUCTURAL_VALUE,
    )
    return FinalValueBinding(
        name=name,
        value=value,
        intents=intents,
        provenance=descriptors,
        redacted=redacted,
    )


def _intent(descriptor: TraceProvenance) -> FinalValueIntent:
    if type(descriptor) is SavedRevisionTraceProvenance:
        return FinalValueIntent.REVISION_REFERENCE
    if type(descriptor) is OmittedTraceProvenance:
        return FinalValueIntent.OMITTED
    if type(descriptor) is ProviderArtifactTraceProvenance:
        return FinalValueIntent.PROVIDER_ARTIFACT
    if type(descriptor) is DerivedTraceProvenance:
        return (
            FinalValueIntent.PROVIDER_ARTIFACT
            if descriptor.artifact is not None
            else FinalValueIntent.STRUCTURAL_VALUE
        )
    return FinalValueIntent.STRUCTURAL_VALUE


def _provider_overlays(
    values: Mapping[str, object],
) -> tuple[ProviderOverlayProvenance, ...]:
    endpoint = str(values.get("api_endpoint") or "")
    overlays = [
        ProviderOverlayProvenance(
            f"parameter:{name}", "explicit" if name in values else "adapter_default"
        )
        for name in _DEFAULT_PROVENANCE_KEYS
    ]
    if endpoint == "anthropic" and values.get("prompt_caching") is True:
        overlays.append(
            ProviderOverlayProvenance("anthropic_cache_overlay", "explicit")
        )
    if endpoint == "qwencloud":
        overlays.append(
            ProviderOverlayProvenance(
                "qwen_api_mode",
                "explicit" if "api_mode" in values else "adapter_default",
            )
        )
    if endpoint in {"moonshot", "zai"} and any(
        key in values
        for key in ("request_timeout", "request_retries", "request_retry_delay")
    ):
        overlays.append(ProviderOverlayProvenance("transport_retry_policy", "explicit"))
    if values.get("provider_continuations"):
        overlays.append(ProviderOverlayProvenance("provider_continuation", "explicit"))
    if values.get("api_key_resolved") is True:
        overlays.append(ProviderOverlayProvenance("credential_decision", "resolved"))
    return tuple(overlays)
