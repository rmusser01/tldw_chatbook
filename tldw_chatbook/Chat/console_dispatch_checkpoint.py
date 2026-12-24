"""Strict, bounded contracts for device-local Console dispatch recovery."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit

from tldw_chatbook.Chat.message_metadata import AgentChatStartMetadata

from tldw_chatbook.Chat.console_library_policy import (
    AUTOMATIC_LIBRARY_SOURCE_TYPES,
    ConsoleAssistantLibraryAccess,
    ConsoleAutoRetrieve,
    ConsoleLibraryPolicySnapshot,
)
from tldw_chatbook.Chat.console_endpoint_provenance import (
    EPHEMERAL_SESSION_ENDPOINT_OMITTED,
    ConsoleEndpointProvenance,
)
from tldw_chatbook.Chat.console_transaction_contribution import (
    ConsolePromotionTransactionContribution,
    ConsoleTransactionContribution,
)


if TYPE_CHECKING:
    from tldw_chatbook.Agents.hooks_v2.continuations import ContinuationReceipt
    from tldw_chatbook.Chat.response_rules.corrections import MachineFollowupReceipt


CHECKPOINT_AUTHORITY_MAX_BYTES = 4096
CHECKPOINT_DESTINATION_MAX_BYTES = 2048
CHECKPOINT_RECONSTRUCTABILITY_MAX_BYTES = 2048

_CANONICAL_ENCODER = json.JSONEncoder(
    ensure_ascii=False,
    separators=(",", ":"),
    allow_nan=False,
)
_POLICY_KEYS = (
    "auto_retrieve",
    "assistant_access",
    "policy_revision",
    "source",
    "error_code",
)
_AUTHORITY_KEYS = (
    "policy",
    "direct_library_tools",
    "source_types",
    "scope_snapshot",
    "provider_intent",
    "attempt_id",
)
_SCOPE_KEYS = ("note_ids", "media_ids", "conversations_allowed")
_INTENT_KEYS = ("provider", "model", "endpoint")
_DESTINATION_KEYS = ("provider", "model", "endpoint_identity", "egress_class")
_RECONSTRUCTABILITY_KEYS = (
    "attachments_reconstructable",
    "evidence_reconstructable",
    "prefill_reconstructable",
    "opaque_reference",
)
_POLICY_SOURCES = {
    "new_session",
    "durable",
    "missing",
    "temporary",
    "unavailable",
}
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}\Z")
_ERROR_CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_OPAQUE_REFERENCE_RE = re.compile(r"opaque:[A-Za-z0-9][A-Za-z0-9._:-]{0,199}\Z")


class ConsoleDispatchCheckpointValidationError(ValueError):
    """A checkpoint value violated its strict bounded storage contract."""


class ConsoleDispatchOwnerExistsError(RuntimeError):
    """A pending reply's checkpoint found another owner in the conversation.

    TASK-33621.195: usually another Console window's reply; the save refuses
    it as the branch guard refuses a Regenerate or Edit & resend.
    """


class ConsoleDispatchCheckpointState(str, Enum):
    """States owned by the device-local operational checkpoint."""

    ACCEPTED = "accepted"
    DISPATCH_STARTED = "dispatch_started"


class ConsoleEgressClass(str, Enum):
    """Conservative provider destination classification."""

    ON_DEVICE = "on_device"
    PRIVATE_NETWORK = "private_network"
    PUBLIC_NETWORK = "public_network"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ConsoleLibraryItemScopeSnapshot:
    """Exact Library item scope frozen for one executing turn."""

    note_ids: tuple[str, ...]
    media_ids: tuple[str, ...]
    conversations_allowed: bool


@dataclass(frozen=True, slots=True)
class ConsoleProviderIntent:
    """Credential-free provider selection captured before resolution."""

    provider: str
    model: str | None
    endpoint: str | None
    endpoint_provenance: ConsoleEndpointProvenance = (
        ConsoleEndpointProvenance.DURABLE_CONFIGURATION
    )


@dataclass(frozen=True, slots=True)
class ConsoleTurnLibraryAuthority:
    """Immutable maximum Library authority for one turn and its subagents."""

    policy: ConsoleLibraryPolicySnapshot = field(repr=False)
    direct_library_tools: bool = field(repr=False)
    source_types: tuple[str, ...] = field(repr=False)
    scope_snapshot: ConsoleLibraryItemScopeSnapshot = field(repr=False)
    provider_intent: ConsoleProviderIntent = field(repr=False)
    attempt_id: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class ConsoleResolvedDestination:
    """Credential-free effective provider destination."""

    provider: str = field(repr=False)
    model: str | None = field(repr=False)
    endpoint_identity: str = field(repr=False)
    egress_class: ConsoleEgressClass = field(repr=False)
    endpoint_provenance: ConsoleEndpointProvenance = (
        ConsoleEndpointProvenance.DURABLE_CONFIGURATION
    )

    continuation_provider: str | None = field(default=None, repr=False)
    continuation_protocol: str | None = field(default=None, repr=False)
    continuation_base_url: str | None = field(default=None, repr=False)
    # Live proof for side-question history. Checkpoint JSON retains the origin
    # and its existing continuation fields; it cannot restore this proof.
    history_disclosure_fingerprint: str = field(default="", repr=False, compare=False)

    @property
    def identity_key(self) -> tuple[str, str | None, str, ConsoleEgressClass]:
        """Return the stable destination identity used by retry revalidation."""
        return (self.provider, self.model, self.endpoint_identity, self.egress_class)


@dataclass(frozen=True, slots=True)
class ConsoleDispatchReconstructability:
    """Presence flags used to decide whether exact retry can be reconstructed."""

    attachments_reconstructable: bool
    evidence_reconstructable: bool
    prefill_reconstructable: bool
    opaque_reference: str | None


def send_reconstructability(
    *,
    preparation: Any,
    echoed_user: Any,
    sent_messages: Sequence[Mapping[str, object]],
    saved_messages: Sequence[Mapping[str, object]],
    skill_bindings: Sequence[object],
    mixins: Sequence[object],
    prepared: Any | None,
    prefilled: bool,
    hook_owner: tuple[Any, ...] | None,
) -> ConsoleDispatchReconstructability:
    """Say what Retry can rebuild of one accepted send (TASK-33621.70).

    A Retry of an accepted or interrupted send rebuilds it from the saved rows.
    Anything else the send changed on the way to the provider is lost, so it
    makes the request unreconstructable: prompt mix-ins, a skill, chat
    dictionaries, world info, staged Library evidence and hook context. So does
    an ``@file`` reference: the chat's live row keeps the typed text, and only
    the request and the saved row hold the file. A frozen "nothing staged"
    decision adds nothing. Evidence an Automatic search found does not count
    either: the Retry searches the Library again, so its evidence may differ
    (owner decision 2026-11-29), and ``saved_messages`` already carries it.

    Args:
        preparation: The accepted turn's preparation.
        echoed_user: The turn's user row as the chat shows it.
        sent_messages: The request rows as accepted for dispatch.
        saved_messages: The saved rows those were built from, with the
            evidence this send's Automatic Library search found, if any.
        skill_bindings: Skills bound to the turn.
        mixins: The turn's prompt mix-ins.
        prepared: The prepared send, whose ``staged_evidence`` is its carried
            evidence lease, or None.
        prefilled: Whether the send used a response prefill.
        hook_owner: The submission's hook owner, whose lifecycle may still hold
            rows for the turn to claim once it is accepted, or None.

    Returns:
        The checkpoint's reconstructability flags.
    """
    lifecycle = hook_owner[0] if hook_owner else None
    return ConsoleDispatchReconstructability(
        attachments_reconstructable=True,
        evidence_reconstructable=preparation.executed_draft == echoed_user.content
        and not getattr(lifecycle, "handoff_pending", False)
        and not skill_bindings
        and not mixins
        and getattr(prepared, "staged_evidence", None) is None
        and list(sent_messages) == list(saved_messages),
        prefill_reconstructable=not prefilled,
        opaque_reference=f"opaque:{preparation.preparation_id}",
    )


@dataclass(frozen=True, slots=True)
class ConsoleDispatchCheckpoint:
    """One validated active-path durable dispatch recovery owner."""

    assistant_message_id: str
    user_message_id: str
    conversation_id: str
    preparation_id: str
    attempt_id: str
    state: ConsoleDispatchCheckpointState
    checkpoint_revision: int
    user_message_version: int
    assistant_message_version: int
    origin: Literal["manual", "queued", "agent_chat_start"]
    queue_entry_id: str | None
    frozen_authority: ConsoleTurnLibraryAuthority
    resolved_destination: ConsoleResolvedDestination
    reconstructability: ConsoleDispatchReconstructability
    agent_chat_start_attempt_id: str | None = None
    mixin_snapshot_schema_version: int | None = None
    #: "Send once without Library" in a temporary chat, whose checkpoint lives
    #: in memory only. A saved turn's ``library_preparation`` record says it.
    library_bypassed: bool = False


@dataclass(frozen=True, slots=True)
class ConsolePendingReplyCheckpoint:
    """The checkpoint a pre-provider reply row is saved with (TASK-33621.195).

    Regenerate, Edit & resend and Continue save an empty ``accepted`` reply row
    before the provider is called. This is its device-local recovery owner,
    written in the same transaction: the turn's frozen Library authority and
    destination, and whether Retry can rebuild its request.
    """

    preparation_id: str
    attempt_id: str
    frozen_authority: ConsoleTurnLibraryAuthority
    resolved_destination: ConsoleResolvedDestination
    reconstructability: ConsoleDispatchReconstructability


@dataclass(frozen=True, slots=True)
class ConsoleDurableTurnAcceptance:
    """Inputs committed for one accepted durable manual or queued turn."""

    conversation_id: str
    user_message_id: str
    assistant_message_id: str
    parent_message_id: str | None
    user_content: str
    attachments: tuple[Mapping[str, object], ...]
    preparation_id: str
    attempt_id: str
    origin: Literal["manual", "queued", "agent_chat_start"]
    queue_entry_id: str | None
    frozen_authority: ConsoleTurnLibraryAuthority
    resolved_destination: ConsoleResolvedDestination
    reconstructability: ConsoleDispatchReconstructability
    contributions: tuple[ConsoleTransactionContribution, ...]
    continuation_receipt: ContinuationReceipt | None = None
    #: The USER row is a new root-level branch beside an existing root; it is
    #: saved with ``MessageMetadata(root_fork=True)`` (see
    #: ``console_legacy_flat_roots``). Valid only with no parent.
    user_root_fork: bool = False
    machine_followup_receipt: MachineFollowupReceipt | None = None
    agent_chat_start_attempt_id: str | None = None
    agent_chat_start: AgentChatStartMetadata | None = None
    handoff_draft_revision: int | None = None


@dataclass(frozen=True, slots=True)
class ConsoleDispatchTransition:
    """Expected-version accepted/dispatch-started state transition."""

    assistant_message_id: str
    expected_state: ConsoleDispatchCheckpointState
    expected_checkpoint_revision: int
    expected_user_message_version: int
    expected_assistant_message_version: int
    new_state: ConsoleDispatchCheckpointState
    new_attempt_id: str
    #: A Retry response's start: the attempt its own press rotated in.
    expected_attempt_id: str | None = None


@dataclass(frozen=True, slots=True)
class ConsoleAssistantSettlement:
    """Expected-version terminal assistant settlement."""

    assistant_message_id: str
    expected_checkpoint_state: ConsoleDispatchCheckpointState
    expected_checkpoint_revision: int
    expected_user_message_version: int
    expected_assistant_message_version: int
    terminal_state: Literal["complete", "stopped", "failed", "discarded"]
    content: str
    metadata_json: str | None
    terminal_receipt_id: str | None = None
    usage_json: str | None = None
    provider_continuation_json: str | None = None
    thinking_blocks_json: str | None = field(default=None, repr=False)
    contributions: tuple[ConsolePromotionTransactionContribution, ...] = field(
        default=(), repr=False
    )


@dataclass(frozen=True, slots=True)
class ConsoleContinuationHandoff:
    """Expected-version ownership transfer to ADR-063 continuation."""

    assistant_message_id: str
    expected_checkpoint_revision: int
    expected_user_message_version: int
    expected_assistant_message_version: int
    provider_continuation_json: str


class ConsoleDispatchResultStatus(str, Enum):
    """Bounded dispatch repository read/write outcomes."""

    COMMITTED = "committed"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    QUARANTINED = "quarantined"


@dataclass(frozen=True, slots=True)
class ConsoleDispatchReadResult:
    """Validated recovery read or explicit inert outcome."""

    status: ConsoleDispatchResultStatus
    checkpoint: ConsoleDispatchCheckpoint | None
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class ConsoleDispatchWriteResult:
    """Dispatch write outcome with exact committed message proof."""

    status: ConsoleDispatchResultStatus
    checkpoint: ConsoleDispatchCheckpoint | None
    committed_message_version: int | None
    committed_payload_hash: str | None


def _strict_load(value: object) -> dict[str, object]:
    if type(value) is not str:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")

    def reject_constant(_value: str) -> None:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, item in pairs:
            if key in result:
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid checkpoint data."
                )
            result[key] = item
        return result

    try:
        decoded = json.loads(
            value,
            parse_constant=reject_constant,
            object_pairs_hook=unique_object,
        )
    except (TypeError, ValueError, json.JSONDecodeError, RecursionError) as exc:
        raise ConsoleDispatchCheckpointValidationError(
            "Invalid checkpoint data."
        ) from exc
    if type(decoded) is not dict:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return cast(dict[str, object], decoded)


def _exact_mapping(value: object, keys: tuple[str, ...]) -> Mapping[str, object]:
    if type(value) is not dict or tuple(cast(dict[str, object], value)) != keys:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return cast(Mapping[str, object], value)


def _string(value: object, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if type(value) is not str or not cast(str, value).strip():
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return cast(str, value)


def _identifier(value: object, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if type(value) is not str or _IDENTIFIER_RE.fullmatch(cast(str, value)) is None:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return cast(str, value)


def _error_code(value: object) -> str | None:
    if value is None:
        return None
    if type(value) is not str or _ERROR_CODE_RE.fullmatch(cast(str, value)) is None:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return cast(str, value)


def _opaque_reference(value: object) -> str | None:
    if value is None:
        return None
    if (
        type(value) is not str
        or _OPAQUE_REFERENCE_RE.fullmatch(cast(str, value)) is None
    ):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return cast(str, value)


def _identifier_tuple(value: object) -> tuple[str, ...]:
    if type(value) is not list:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    items = tuple(_identifier(item) for item in cast(list[object], value))
    if len(set(items)) != len(items):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return cast(tuple[str, ...], items)


def _credential_free_endpoint(value: str | None) -> bool:
    if value is None:
        return True
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    return (
        parsed.username is None
        and parsed.password is None
        and not parsed.query
        and not parsed.fragment
    )


def _bounded_dump(value: Mapping[str, object], cap: int) -> str:
    try:
        rendered = _CANONICAL_ENCODER.encode(value)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ConsoleDispatchCheckpointValidationError(
            "Invalid checkpoint data."
        ) from exc
    if len(rendered.encode("utf-8")) > cap:
        raise ConsoleDispatchCheckpointValidationError("Checkpoint data is too large.")
    return rendered


def _authority_value(authority: ConsoleTurnLibraryAuthority) -> dict[str, object]:
    policy = authority.policy
    valid_source_shape = (
        (
            policy.source == "durable"
            and type(policy.policy_revision) is int
            and policy.policy_revision >= 1
            and policy.error_code is None
        )
        or (
            policy.source in {"new_session", "temporary"}
            and policy.policy_revision is None
            and policy.error_code is None
        )
        or (
            policy.source in {"missing", "unavailable"}
            and policy.policy_revision is None
            and policy.auto_retrieve is ConsoleAutoRetrieve.NEVER
            and policy.assistant_access is ConsoleAssistantLibraryAccess.BLOCKED
            and (policy.source != "missing" or policy.error_code is None)
        )
    )
    if (
        not isinstance(policy.auto_retrieve, ConsoleAutoRetrieve)
        or not isinstance(policy.assistant_access, ConsoleAssistantLibraryAccess)
        or policy.source not in _POLICY_SOURCES
        or not valid_source_shape
        or type(authority.direct_library_tools) is not bool
        or type(authority.scope_snapshot.conversations_allowed) is not bool
        or authority.source_types != AUTOMATIC_LIBRARY_SOURCE_TYPES
    ):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    error_code = _error_code(policy.error_code)
    provider = _string(authority.provider_intent.provider)
    model = _string(authority.provider_intent.model, optional=True)
    endpoint = _string(
        (
            None
            if authority.provider_intent.endpoint_provenance
            == ConsoleEndpointProvenance.EPHEMERAL_SESSION
            else authority.provider_intent.endpoint
        ),
        optional=True,
    )
    if not _credential_free_endpoint(endpoint):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return {
        "policy": {
            "auto_retrieve": policy.auto_retrieve.value,
            "assistant_access": policy.assistant_access.value,
            "policy_revision": policy.policy_revision,
            "source": policy.source,
            "error_code": error_code,
        },
        "direct_library_tools": authority.direct_library_tools,
        "source_types": list(_validated_identifier_tuple(authority.source_types)),
        "scope_snapshot": {
            "note_ids": list(
                _validated_identifier_tuple(authority.scope_snapshot.note_ids)
            ),
            "media_ids": list(
                _validated_identifier_tuple(authority.scope_snapshot.media_ids)
            ),
            "conversations_allowed": authority.scope_snapshot.conversations_allowed,
        },
        "provider_intent": {
            "provider": provider,
            "model": model,
            "endpoint": endpoint,
        },
        "attempt_id": _identifier(authority.attempt_id),
    }


def _validated_identifier_tuple(value: object) -> tuple[str, ...]:
    if type(value) is not tuple:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    items = tuple(_identifier(item) for item in cast(tuple[object, ...], value))
    if len(set(items)) != len(items):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return cast(tuple[str, ...], items)


def dump_console_turn_library_authority_json(
    authority: ConsoleTurnLibraryAuthority,
) -> str:
    """Serialize frozen authority to canonical bounded JSON."""
    if not isinstance(authority, ConsoleTurnLibraryAuthority):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return _bounded_dump(_authority_value(authority), CHECKPOINT_AUTHORITY_MAX_BYTES)


def parse_console_turn_library_authority_json(
    value: object,
) -> ConsoleTurnLibraryAuthority:
    """Strictly parse canonical bounded frozen authority JSON."""
    if (
        type(value) is not str
        or len(value.encode("utf-8")) > CHECKPOINT_AUTHORITY_MAX_BYTES
    ):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    data = _exact_mapping(_strict_load(value), _AUTHORITY_KEYS)
    policy = _exact_mapping(data["policy"], _POLICY_KEYS)
    scope = _exact_mapping(data["scope_snapshot"], _SCOPE_KEYS)
    intent = _exact_mapping(data["provider_intent"], _INTENT_KEYS)
    error_code = _error_code(policy["error_code"])
    try:
        auto_retrieve = ConsoleAutoRetrieve(_string(policy["auto_retrieve"]))
        assistant_access = ConsoleAssistantLibraryAccess(
            _string(policy["assistant_access"])
        )
    except ValueError as exc:
        raise ConsoleDispatchCheckpointValidationError(
            "Invalid checkpoint data."
        ) from exc
    valid_source_shape = (
        (
            policy["source"] == "durable"
            and type(policy["policy_revision"]) is int
            and cast(int, policy["policy_revision"]) >= 1
            and error_code is None
        )
        or (
            policy["source"] in {"new_session", "temporary"}
            and policy["policy_revision"] is None
            and error_code is None
        )
        or (
            policy["source"] in {"missing", "unavailable"}
            and policy["policy_revision"] is None
            and auto_retrieve is ConsoleAutoRetrieve.NEVER
            and assistant_access is ConsoleAssistantLibraryAccess.BLOCKED
            and (policy["source"] != "missing" or error_code is None)
        )
    )
    source_types = _identifier_tuple(data["source_types"])
    if (
        type(data["direct_library_tools"]) is not bool
        or type(scope["conversations_allowed"]) is not bool
        or policy["source"] not in _POLICY_SOURCES
        or not valid_source_shape
        or source_types != AUTOMATIC_LIBRARY_SOURCE_TYPES
    ):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    endpoint = _string(intent["endpoint"], optional=True)
    if not _credential_free_endpoint(endpoint):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    try:
        authority = ConsoleTurnLibraryAuthority(
            policy=ConsoleLibraryPolicySnapshot(
                auto_retrieve=auto_retrieve,
                assistant_access=assistant_access,
                policy_revision=cast(int | None, policy["policy_revision"]),
                source=cast(
                    Literal[
                        "new_session",
                        "durable",
                        "missing",
                        "temporary",
                        "unavailable",
                    ],
                    policy["source"],
                ),
                error_code=error_code,
            ),
            direct_library_tools=cast(bool, data["direct_library_tools"]),
            source_types=source_types,
            scope_snapshot=ConsoleLibraryItemScopeSnapshot(
                note_ids=_identifier_tuple(scope["note_ids"]),
                media_ids=_identifier_tuple(scope["media_ids"]),
                conversations_allowed=cast(bool, scope["conversations_allowed"]),
            ),
            provider_intent=ConsoleProviderIntent(
                provider=cast(str, _string(intent["provider"])),
                model=_string(intent["model"], optional=True),
                endpoint=endpoint,
            ),
            attempt_id=cast(str, _identifier(data["attempt_id"])),
        )
    except ValueError as exc:
        raise ConsoleDispatchCheckpointValidationError(
            "Invalid checkpoint data."
        ) from exc
    if dump_console_turn_library_authority_json(authority) != value:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return authority


def dump_console_resolved_destination_json(
    destination: ConsoleResolvedDestination,
) -> str:
    """Serialize a credential-free resolved destination to canonical JSON."""
    if not isinstance(destination, ConsoleResolvedDestination) or not isinstance(
        destination.egress_class, ConsoleEgressClass
    ):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    endpoint_identity = cast(
        str,
        _string(
            EPHEMERAL_SESSION_ENDPOINT_OMITTED
            if destination.endpoint_provenance
            == ConsoleEndpointProvenance.EPHEMERAL_SESSION
            else destination.endpoint_identity
        ),
    )
    if not _credential_free_endpoint(endpoint_identity):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    data = {
        "provider": _string(destination.provider),
        "model": _string(destination.model, optional=True),
        "endpoint_identity": endpoint_identity,
        "egress_class": destination.egress_class.value,
    }
    values = (
        destination.continuation_provider,
        destination.continuation_protocol,
        destination.continuation_base_url,
    )
    if any(value is not None for value in values):
        from tldw_chatbook.Provider_Contract.provider_continuation import (
            ContinuationRestoreTarget,
            validate_continuation_target,
        )

        try:
            validate_continuation_target(
                ContinuationRestoreTarget(
                    provider=values[0],
                    protocol=values[1],
                    model=destination.model,
                    api_base_url=values[2],
                    selected_provider=destination.provider,
                )
            )
        except ValueError:
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid checkpoint data."
            ) from None
        if (
            destination.endpoint_provenance
            != ConsoleEndpointProvenance.EPHEMERAL_SESSION
        ):
            data.update(
                schema_version=2,
                continuation_provider=values[0],
                continuation_protocol=values[1],
                continuation_base_url=values[2],
            )
    return _bounded_dump(data, CHECKPOINT_DESTINATION_MAX_BYTES)


def parse_console_resolved_destination_json(
    value: object,
) -> ConsoleResolvedDestination:
    """Strictly parse a canonical bounded resolved destination."""
    if (
        type(value) is not str
        or len(value.encode("utf-8")) > CHECKPOINT_DESTINATION_MAX_BYTES
    ):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    raw = _strict_load(value)
    version = raw.get("schema_version") if type(raw) is dict else None
    keys = _DESTINATION_KEYS
    if version is not None:
        if type(version) is not int or version != 2:
            raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
        keys += (
            "schema_version",
            "continuation_provider",
            "continuation_protocol",
            "continuation_base_url",
        )
    data = _exact_mapping(raw, keys)
    endpoint_identity = cast(str, _string(data["endpoint_identity"]))
    if not _credential_free_endpoint(endpoint_identity):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    try:
        destination = ConsoleResolvedDestination(
            provider=cast(str, _string(data["provider"])),
            model=_string(data["model"], optional=True),
            endpoint_identity=endpoint_identity,
            egress_class=ConsoleEgressClass(_string(data["egress_class"])),
            continuation_provider=_string(data["continuation_provider"])
            if version == 2
            else None,
            continuation_protocol=_string(data["continuation_protocol"])
            if version == 2
            else None,
            continuation_base_url=_string(data["continuation_base_url"])
            if version == 2
            else None,
            endpoint_provenance=(
                ConsoleEndpointProvenance.EPHEMERAL_SESSION
                if endpoint_identity == EPHEMERAL_SESSION_ENDPOINT_OMITTED
                else ConsoleEndpointProvenance.DURABLE_CONFIGURATION
            ),
        )
    except ValueError as exc:
        raise ConsoleDispatchCheckpointValidationError(
            "Invalid checkpoint data."
        ) from exc
    if dump_console_resolved_destination_json(destination) != value:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return destination


def dump_console_dispatch_reconstructability_json(
    reconstructability: ConsoleDispatchReconstructability,
) -> str:
    """Serialize bounded reconstructability flags and an opaque reference."""
    if not isinstance(reconstructability, ConsoleDispatchReconstructability) or any(
        type(value) is not bool
        for value in (
            reconstructability.attachments_reconstructable,
            reconstructability.evidence_reconstructable,
            reconstructability.prefill_reconstructable,
        )
    ):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return _bounded_dump(
        {
            "attachments_reconstructable": reconstructability.attachments_reconstructable,
            "evidence_reconstructable": reconstructability.evidence_reconstructable,
            "prefill_reconstructable": reconstructability.prefill_reconstructable,
            "opaque_reference": _opaque_reference(reconstructability.opaque_reference),
        },
        CHECKPOINT_RECONSTRUCTABILITY_MAX_BYTES,
    )


def parse_console_dispatch_reconstructability_json(
    value: object,
) -> ConsoleDispatchReconstructability:
    """Strictly parse canonical bounded reconstructability JSON."""
    if (
        type(value) is not str
        or len(value.encode("utf-8")) > CHECKPOINT_RECONSTRUCTABILITY_MAX_BYTES
    ):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    data = _exact_mapping(_strict_load(value), _RECONSTRUCTABILITY_KEYS)
    if any(type(data[key]) is not bool for key in _RECONSTRUCTABILITY_KEYS[:3]):
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    reconstructability = ConsoleDispatchReconstructability(
        attachments_reconstructable=cast(bool, data["attachments_reconstructable"]),
        evidence_reconstructable=cast(bool, data["evidence_reconstructable"]),
        prefill_reconstructable=cast(bool, data["prefill_reconstructable"]),
        opaque_reference=_opaque_reference(data["opaque_reference"]),
    )
    if dump_console_dispatch_reconstructability_json(reconstructability) != value:
        raise ConsoleDispatchCheckpointValidationError("Invalid checkpoint data.")
    return reconstructability
