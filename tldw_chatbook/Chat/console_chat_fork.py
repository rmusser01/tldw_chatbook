"""Pure immutable contracts for projecting one Console chat into a fork."""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from typing import TYPE_CHECKING, Literal

from PIL import Image as PILImage

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
    ConsoleMessageStatus,
    CONSOLE_FORK_TITLE_MAX_LENGTH as CONSOLE_FORK_TITLE_MAX_LENGTH,
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
    GenerationVariantMeta,
    is_valid_canonical_tool_id,
    validate_console_fork_title,
    MessageAttachment,
)
from tldw_chatbook.Chat.attachment_core import MAX_ATTACHMENT_BYTES, MAX_IMAGE_BYTES
from tldw_chatbook.Chat.console_context_policy import (
    CompactionFailureBehavior,
    ConsoleContextPolicyOverrides,
    ContextBudgetMode,
    ContextCarryForwardMode,
    ContextCompactionMode,
    ContextCompactionRepresentation,
)
from tldw_chatbook.Chat.console_generation_settings_metadata import (
    snapshot_from_session_settings,
)
from tldw_chatbook.Chat.console_library_policy import (
    ConsoleAssistantLibraryAccess,
    ConsoleAutoRetrieve,
    ConsoleLibraryPolicyCandidate,
)
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
    sanitize_fork_project_instruction_state,
)
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_session_endpoint_policy import (
    ConsoleEndpointPolicyState,
    ConsoleEphemeralEndpointPolicy,
)
from tldw_chatbook.Chat.console_speech_preferences import ConsoleSpeechPreferences
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    ThinkingHistoryPolicy,
    normalize_thinking_history_policy,
)
from tldw_chatbook.Chat.message_metadata import (
    MESSAGE_ORIGIN_QUEUED_DELEGATION,
    is_delegated_message_json,
)
from tldw_chatbook.Chat.rag_scope import RagScope, ScopeItem
from tldw_chatbook.Event_Handlers.Chat_Events.chat_image_events import (
    PAYLOAD_FORMAT_MIME,
)
from tldw_chatbook.Utils.input_validation import escape_markup

from tldw_chatbook.Chat.console_prompt_mixins import MixinForkState

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_chat_store import (
        CapturePolicyState,
        ConsoleChatSession,
    )
    from tldw_chatbook.Chat.console_trace_repository import TraceForkBoundary
    from tldw_chatbook.Video_Generation.video_metadata import VideoGenerationMetadata


CONSOLE_FORK_FINGERPRINT_JSON_MAX_BYTES = 64 * 1024
CONSOLE_FORK_VIDEO_TOMBSTONE_CONTENT = (
    "[video unavailable] The generated video expired; regenerate to recreate it."
)
CONSOLE_FORK_MESSAGE_METADATA_KEY = "console_fork"
_CONSOLE_FORK_IDENTITY_TEXT_MAX_BYTES = 256
_CONSOLE_FORK_FINGERPRINT_DOMAIN = b"tldw_chatbook.console.chat-fork.v1\0"

ConsoleForkDurability = Literal["temporary", "durable", "unsaved_persistable"]
ConsoleForkCitationState = Literal["active_required", "unavailable", "none"]


def encode_console_fork_message_metadata(
    status: ConsoleMessageStatus,
    attachment_display_name: str,
    trace_turn_id: str | None = None,
    *,
    delegated: bool = False,
    delegated_agent: str = "",
) -> str | None:
    """Encode the fork-only durable facts that have no schema column.

    Args:
        status: Durable projected message status.
        attachment_display_name: Sanitized attachment label retained by the fork.
        trace_turn_id: Optional source trace-turn alias for lineage reconstruction.
        delegated: Whether the row is a request to an agent. The copy keeps
            that mark but no link to the agent's run.
        delegated_agent: The name that agent had, for a delegated row.

    Returns:
        Canonical JSON metadata, or None when no fork-only facts need storage.

    Raises:
        TypeError: If the attachment label is not text.
        ValueError: If the status or trace-turn identity is not durable and valid.
    """

    if status not in {"complete", "stopped", "failed"}:
        raise ValueError("Fork message status is not durable.")
    if not isinstance(attachment_display_name, str):
        raise TypeError("Fork attachment display name must be text.")
    if trace_turn_id is not None and (
        type(trace_turn_id) is not str
        or not trace_turn_id
        or len(trace_turn_id.encode("utf-8")) > _CONSOLE_FORK_IDENTITY_TEXT_MAX_BYTES
    ):
        raise ValueError("Fork trace turn id is invalid.")
    if (
        status == "complete"
        and not attachment_display_name
        and trace_turn_id is None
        and not delegated
    ):
        return None
    return json.dumps(
        {
            **({"origin": MESSAGE_ORIGIN_QUEUED_DELEGATION} if delegated else {}),
            **({"delegated_agent": delegated_agent} if delegated_agent else {}),
            CONSOLE_FORK_MESSAGE_METADATA_KEY: {
                "version": 2,
                "status": status,
                "attachment_display_name": attachment_display_name,
                "trace_turn_id": trace_turn_id,
            }
        },
        sort_keys=True,
    )


def parse_console_fork_message_metadata(
    raw: str | None,
) -> tuple[ConsoleMessageStatus, str, str | None] | None:
    """Decode strict fork-only local metadata, degrading foreign rows."""

    if not raw:
        return None
    try:
        decoded = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(decoded, dict):
        return None
    if is_delegated_message_json(raw):
        decoded.pop("origin")
        decoded.pop("delegated_agent", None)
    envelope_keys = {CONSOLE_FORK_MESSAGE_METADATA_KEY}
    marker_keys = {"mixin_attempt_id", "mixin_snapshot_schema_version"}
    if set(decoded) == envelope_keys | marker_keys:
        # These body-free facts describe retained history, never execution authority.
        if (
            type(decoded["mixin_attempt_id"]) is not str
            or not decoded["mixin_attempt_id"]
            or type(decoded["mixin_snapshot_schema_version"]) is not int
            or decoded["mixin_snapshot_schema_version"] != 1
        ):
            return None
    elif set(decoded) != envelope_keys:
        return None
    payload = decoded[CONSOLE_FORK_MESSAGE_METADATA_KEY]
    if not isinstance(payload, dict):
        return None
    version = payload.get("version")
    expected_keys = (
        {"version", "status", "attachment_display_name"}
        if version == 1
        else {
            "version",
            "status",
            "attachment_display_name",
            "trace_turn_id",
        }
        if version == 2
        else set()
    )
    if not expected_keys or set(payload) != expected_keys:
        return None
    status = payload.get("status")
    label = payload.get("attachment_display_name")
    trace_turn_id = payload.get("trace_turn_id") if version == 2 else None
    if (
        type(version) is not int
        or type(status) is not str
        or status not in {"complete", "stopped", "failed"}
        or type(label) is not str
        or (
            trace_turn_id is not None
            and (
                type(trace_turn_id) is not str
                or not trace_turn_id
                or len(trace_turn_id.encode("utf-8"))
                > _CONSOLE_FORK_IDENTITY_TEXT_MAX_BYTES
            )
        )
    ):
        return None
    return status, label, trace_turn_id


@dataclass(frozen=True, slots=True)
class ConsoleForkEligibility:
    """Store-approved availability for one captured fork boundary."""

    eligible: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ConsoleForkLineageFence:
    """Stable source facts for one message in a captured active lineage."""

    native_message_id: str
    persisted_message_id: str | None
    native_parent_id: str | None
    turn_id: str | None
    role: ConsoleMessageRole
    status: ConsoleMessageStatus
    visible_content: str
    visible_variant_id: str | None
    sibling_identity: tuple[str, ...]
    persisted_revision: int | None
    persisted_content: str | None
    attachment_fingerprint: str
    trace_turn_id: str | None = None
    delegated: bool = False
    delegated_agent: str = ""


@dataclass(frozen=True, slots=True)
class ConsoleForkImageSelectionFence:
    """Screen-owned selected generated-image position and payload token."""

    native_message_id: str
    selected_position: int
    browse_revision: int
    attachment_meta_fingerprint: str


@dataclass(frozen=True, slots=True)
class ConsoleForkFence:
    """Immutable source identity and active-lineage fence opened by the dialog."""

    source_session_id: str
    source_conversation_id: str | None
    source_conversation_version: int | str | None
    source_active_leaf_persisted_message_id: str | None
    source_durability: ConsoleForkDurability
    source_title: str
    source_configuration_fingerprint: str
    boundary_message_id: str
    lineage: tuple[ConsoleForkLineageFence, ...]
    image_selections: tuple[ConsoleForkImageSelectionFence, ...]
    trace_boundary: TraceForkBoundary | None = None
    prompt_mixin_history: MixinForkState | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class ConsoleForkProjectedAttachment:
    """One copied attachment rebuilt under a fresh fork message owner."""

    owner_native_message_id: str
    owner_persisted_message_id: str | None
    position: int
    data: bytes
    mime_type: str
    display_name: str


@dataclass(frozen=True, slots=True)
class ConsoleForkProjectedGeneration:
    """One copied generated-image provenance row with a fresh owner."""

    owner_native_message_id: str
    owner_persisted_message_id: str | None
    position: int
    prompt: str
    negative_prompt: str
    backend: str
    model: str | None
    seed: int | None
    style: str | None
    params_json: str


@dataclass(frozen=True, slots=True)
class ConsoleForkProjectedVideoTombstone:
    """Bounded regeneration facts for an intentionally unavailable fork video."""

    owner_native_message_id: str
    owner_persisted_message_id: str | None
    source_fingerprint: str
    prompt: str
    negative_prompt: str
    backend: str
    model: str | None
    seed: int | None
    duration_seconds: float | None
    fps: float | None
    width: int | None
    height: int | None
    ratio: str | None
    source_image_message_id: str | None
    container: str


@dataclass(frozen=True, slots=True)
class ConsoleForkProjectedMessage:
    """One independently owned USER/ASSISTANT message in a fork snapshot."""

    source_native_message_id: str
    source_persisted_message_id: str | None
    source_persisted_revision: int | None
    source_persisted_content: str | None
    native_message_id: str
    persisted_message_id: str | None
    native_parent_id: str | None
    persisted_parent_id: str | None
    turn_id: str | None
    visible_variant_id: str | None
    role: ConsoleMessageRole
    status: ConsoleMessageStatus
    content: str
    trace_turn_id: str | None = None
    attachments: tuple[ConsoleForkProjectedAttachment, ...] = ()
    generation_metadata: tuple[ConsoleForkProjectedGeneration, ...] = ()
    video_tombstone: ConsoleForkProjectedVideoTombstone | None = None
    delegated: bool = False
    delegated_agent: str = ""


@dataclass(frozen=True, slots=True)
class ConsoleForkConfigurationSnapshot:
    """Allowlisted declarative configuration for future fork turns."""

    workspace_id: str
    settings: ConsoleSessionSettings
    rag_scope: RagScope | None
    context_policy_overrides: ConsoleContextPolicyOverrides
    library_policy: ConsoleLibraryPolicyCandidate
    runtime_backend: str
    assistant_kind: str | None
    assistant_id: str | None
    assistant_authority_id: str | None
    persona_memory_mode: str | None
    character_id: int | None
    character_name: str | None
    user_display_name_override: str | None
    character_system_template: str | None
    speech_preferences: ConsoleSpeechPreferences
    project_instruction_state: ProjectInstructionControlState
    thinking_history_policy: ThinkingHistoryPolicy = "auto"
    ephemeral_endpoint_policy: ConsoleEphemeralEndpointPolicy | None = None
    tool_overrides: ConsoleSessionToolOverrides = field(
        default_factory=ConsoleSessionToolOverrides
    )
    # The chat's own trace choices; None follows the global default (ADR-337 §11).
    capture_enabled: bool | None = None
    pii_redaction_enabled: bool | None = None


@dataclass(frozen=True, slots=True)
class ConsoleForkCitationLink:
    """Required governed-citation state for one copied durable message."""

    source_persisted_message_id: str
    source_revision: int
    state: ConsoleForkCitationState
    trace_id: str | None


@dataclass(frozen=True, slots=True)
class ConsoleChatForkSnapshot:
    """Complete immutable input for durable commit or detached publication."""

    fork_session_id: str
    fork_conversation_id: str | None
    title: str
    source_session_id: str
    source_conversation_id: str | None
    source_conversation_version: int | str | None
    source_active_leaf_persisted_message_id: str | None
    source_boundary_persisted_message_id: str | None
    durable: bool
    messages: tuple[ConsoleForkProjectedMessage, ...]
    configuration: ConsoleForkConfigurationSnapshot
    citation_links: tuple[ConsoleForkCitationLink, ...]
    trace_boundary: TraceForkBoundary | None = None
    prompt_mixin_history: MixinForkState | None = field(default=None, repr=False)


def require_fork_trace_choices(
    session_or_state: ConsoleChatSession | CapturePolicyState,
) -> None:
    """Refuse to fork while the source's saved trace choices are unread.

    A failed read leaves both choices empty and the save pending. Copying that
    would give the fork the global default for good, even over a saved Capture
    Off. After a failed save the live choices are set, and are safe to copy.

    Args:
        session_or_state: The live source session or an immutable
            ``CapturePolicyState`` snapshot.

    Raises:
        ValueError: User-facing wording when the choices are unknown.
    """

    if hasattr(session_or_state, "save_pending"):
        save_pending = bool(session_or_state.save_pending)
        capture_enabled = session_or_state.conversation_capture_enabled
        pii_enabled = session_or_state.conversation_pii_redaction_enabled
    else:
        save_pending = bool(session_or_state.capture_policy_save_pending)
        capture_enabled = session_or_state.capture_enabled_override
        pii_enabled = session_or_state.pii_redaction_enabled_override
    if save_pending and capture_enabled is None and pii_enabled is None:
        raise ValueError(
            "This chat's Capture and PII choices could not be read. "
            "Open Trace Privacy to read them again, then fork."
        )


def normalize_fork_title(title: str) -> str:
    """Return one nonblank Console title bounded by the shared title helper.

    Args:
        title: Proposed user-visible fork title.

    Returns:
        The collapsed title capped at ``CONSOLE_FORK_TITLE_MAX_LENGTH``.

    Raises:
        ValueError: If the normalized title is blank.
    """

    return validate_console_fork_title(title)


def default_fork_title(source_title: str) -> str:
    """Return the bounded default title for a fork naming dialog.

    Args:
        source_title: Current source-chat display title.

    Returns:
        A bounded ``Forked from …`` title or the approved untitled fallback.
    """

    source = " ".join(str(source_title or "").split())
    candidate = f"Forked from {source}" if source else "Untitled chat — fork"
    return normalize_fork_title(candidate)


_CONSOLE_FORK_ROW_KINDS = {
    ConsoleMessageRole.USER: "User message",
    ConsoleMessageRole.ASSISTANT: "Assistant reply",
    ConsoleMessageRole.SYSTEM: "System note",
}
_CONSOLE_FORK_ROW_EXCERPT_CHARS = 40
# Only these states hold real text; any other row's content is a placeholder
# ("Response discarded.") or still changing, so it is never quoted.
_CONSOLE_FORK_QUOTABLE_STATUSES = frozenset({"complete", "stopped", "failed"})
# An unfinished boundary is waited on, not refused: no fallback is offered.
_CONSOLE_FORK_UNFINISHED_STATUSES = frozenset({"pending", "streaming"})
_CONSOLE_FORK_UNLINKED = "isn't linked to the message before it in the saved chat"
CONSOLE_FORK_SAVED_HISTORY_UNAVAILABLE = (
    "This chat's saved history is unavailable, so it can't be forked."
)
CONSOLE_FORK_SAVED_HISTORY_MISMATCH = (
    "This chat's saved history doesn't match what's on screen, so this message "
    "can't be forked."
)


def console_fork_skips(message: ConsoleChatMessage) -> bool:
    """Return whether a native node is left out of a fork (ADR-334 §2).

    The fork source is the USER/ASSISTANT parent chain. SYSTEM rows -- /help,
    /doctor, unknown-command hints and other command feedback, saved or not --
    are excluded instead of refusing the fork (TASK-33621.10). A copied row's
    live parent link is still checked against its nearest saved ancestor (which
    may be a saved SYSTEM row); the durable commit's source re-check walks past
    saved SYSTEM rows.

    Args:
        message: A native node on the fork source's active path.

    Returns:
        True when the node is left out of the copied lineage.
    """

    return message.role is ConsoleMessageRole.SYSTEM


def console_fork_source_ids(
    active_ids: Sequence[str],
    boundary_id: str,
    nodes: Mapping[str, ConsoleChatMessage],
) -> list[str]:
    """Return the active path through ``boundary_id`` minus skipped notes.

    Args:
        active_ids: The session's active path, root first.
        boundary_id: The selected fork boundary; always kept.
        nodes: The session's native nodes by id. An id missing here is kept,
            so the caller's eligibility check refuses it.

    Returns:
        The ids a fork through ``boundary_id`` copies, root first.

    Raises:
        ValueError: If ``boundary_id`` is not on ``active_ids``.
    """

    boundary_index = list(active_ids).index(boundary_id)
    return [
        native_id
        for native_id in active_ids[:boundary_index]
        if native_id not in nodes or not console_fork_skips(nodes[native_id])
    ] + [boundary_id]


def describe_console_fork_row(message: ConsoleChatMessage) -> str:
    """Name one transcript row the way the user sees it.

    A row that is not complete leads with its state ("failed Assistant
    reply"), and only real text is quoted as a short excerpt -- never a
    discarded row's placeholder or a reply that is still streaming. The
    excerpt is markup-escaped: every surface showing a fork refusal (the
    action guide ``Static``, the Fork tooltip, ``notify`` toasts) parses
    Textual content markup, and a quoted ``[/]`` raised ``MarkupError``.

    Args:
        message: The row to name.

    Returns:
        The row's kind, led by its state unless complete, plus a quoted
        excerpt when it holds real text, e.g. ``User message "first q"``.
    """

    kind = _CONSOLE_FORK_ROW_KINDS.get(message.role, "message")
    label = kind if message.status == "complete" else f"{message.status} {kind}"
    text = (
        " ".join(str(message.content or "").split())
        if message.status in _CONSOLE_FORK_QUOTABLE_STATUSES
        else ""
    )
    if len(text) > _CONSOLE_FORK_ROW_EXCERPT_CHARS:
        text = text[: _CONSOLE_FORK_ROW_EXCERPT_CHARS - 1].rstrip() + "…"
    # Escaped after the cut, so a ``[`` the cut leaves is still escaped.
    return f'{label} "{escape_markup(text)}"' if text else label


def _console_fork_row_problem(
    message: ConsoleChatMessage | None,
    *,
    durable: bool,
    persisted_parent: Callable[[ConsoleChatMessage], str | None],
    state_is_eligible: Callable[[object, object], bool],
    visible_content: Callable[[ConsoleChatMessage], str],
) -> tuple[str, str] | None:
    """Return ``(boundary_reason, earlier_row_clause)`` or ``None`` if copyable."""

    if message is None:
        return "Message is not forkable.", "can't be copied into a fork"
    if message.generation_projection_quarantined:
        return (
            "Canonical generation is unavailable; reload before forking.",
            "has an unavailable canonical generation; reload before forking",
        )
    if message.status in _CONSOLE_FORK_UNFINISHED_STATUSES:
        return "Wait for this message to finish before forking.", "isn't finished yet"
    if message.status == "discarded":
        return "Discarded messages cannot be forked.", "can't be copied into a fork"
    if not state_is_eligible(message.role, message.status):
        return (
            "Only complete user messages can be forked."
            if message.role is ConsoleMessageRole.USER
            else "Only user and assistant messages can be forked.",
            "can't be copied into a fork",
        )
    try:
        content = visible_content(message)
    except ValueError as exc:
        return str(exc), "can't be copied into a fork"
    if not content.strip():
        return (
            "This partial response has no content to fork."
            if message.status in {"stopped", "failed"}
            else "Message must contain stable completed text before forking.",
            "has no text to copy",
        )
    if durable and not message.persisted_message_id:
        return (
            "This message has not been saved yet. Try Fork again after it is saved.",
            "isn't saved yet",
        )
    if durable and message.parent_message_id != persisted_parent(message):
        # No "reopen the chat" advice: a legacy flat-parent chat reloads with
        # the same missing link, so that promise could not be kept.
        return (
            f"This message {_CONSOLE_FORK_UNLINKED}, so it can't be forked.",
            _CONSOLE_FORK_UNLINKED,
        )
    return None


def console_fork_prefix_refusal(
    prefix: Sequence[str],
    nodes: Mapping[str, ConsoleChatMessage],
    *,
    durable: bool,
    persisted_parent: Callable[[ConsoleChatMessage], str | None],
    state_is_eligible: Callable[[object, object], bool],
    visible_content: Callable[[ConsoleChatMessage], str],
    can_fork: Callable[[str], bool],
) -> str | None:
    """Refuse on the first uncopyable lineage row, or return ``None``.

    Every row the fence copies is checked -- including the saved parent link
    the fence re-checks -- so Fork is never offered for a boundary whose fence
    would then be refused. A refusal names the blocking row (the selected one,
    or an EARLIER row it names) and the nearest boundary before that row which
    ``can_fork`` accepts (TASK-33621.10). An unfinished selected row is waited
    on, not refused, so it only says to wait.

    Args:
        prefix: Copied lineage through the boundary (``console_fork_source_ids``).
        nodes: The session's native nodes by id.
        durable: Whether the source is a saved conversation.
        persisted_parent: The saved parent a row's live link must mirror.
        state_is_eligible: ``(role, status)`` fork-state predicate.
        visible_content: Returns a row's visible text; ``ValueError`` refuses.
        can_fork: Full eligibility of an earlier boundary. Every row before the
            blocking one already passed here, so it cannot recurse further.

    Returns:
        The user-facing refusal, or ``None`` when every copied row passes.
    """

    for index, native_id in enumerate(prefix):
        blocker = nodes.get(native_id)
        problem = _console_fork_row_problem(
            blocker,
            durable=durable,
            persisted_parent=persisted_parent,
            state_is_eligible=state_is_eligible,
            visible_content=visible_content,
        )
        if problem is None:
            continue
        is_boundary = index == len(prefix) - 1
        if (
            is_boundary
            and blocker is not None
            and blocker.status in _CONSOLE_FORK_UNFINISHED_STATUSES
        ):
            return problem[0]
        parent_id = prefix[index - 1] if index else None
        fallback = (
            f" Fork from the {describe_console_fork_row(nodes[parent_id])} instead."
            if parent_id and can_fork(parent_id)
            else " No earlier message can be forked."
        )
        if is_boundary:
            return problem[0] + fallback
        row = f"The {describe_console_fork_row(blocker)}" if blocker else "A message"
        return f"{row} above this message {problem[1]}.{fallback}"
    return None


def check_console_fork_saved_tail(
    active_path: Sequence[str],
    nodes: Mapping[str, ConsoleChatMessage],
    boundary_id: str,
    active_leaf_id: str,
) -> None:
    """Refuse unless the live rows after ``boundary_id`` reach the saved leaf.

    The durable fork commit re-reads the saved chain from the conversation's
    active leaf back to the boundary, so every live row between them must be
    saved and linked to the row before it. Unsaved command notes were never
    written and are skipped. A refusal names the first row that breaks the
    chain (TASK-33621.10); no boundary up to that row can be forked.

    Args:
        active_path: The session's active path, root first.
        nodes: The session's native nodes by id.
        boundary_id: The selected fork boundary on ``active_path``.
        active_leaf_id: The conversation's saved active leaf id.

    Raises:
        ValueError: User-facing wording when the saved chain is broken.
    """

    boundary_index = list(active_path).index(boundary_id)
    leaf_index = next(
        (
            index
            for index, native_id in enumerate(active_path)
            if nodes[native_id].persisted_message_id == active_leaf_id
        ),
        None,
    )
    if leaf_index is None or leaf_index < boundary_index:
        raise ValueError(CONSOLE_FORK_SAVED_HISTORY_MISMATCH)
    previous_id = nodes[boundary_id].persisted_message_id
    for native_id in active_path[boundary_index + 1 : leaf_index + 1]:
        message = nodes[native_id]
        if console_fork_skips(message) and message.persisted_message_id is None:
            continue
        if (
            type(message.persisted_message_id) is not str
            or not message.persisted_message_id
        ):
            problem = "isn't saved yet"
        elif message.parent_message_id != previous_id:
            problem = _CONSOLE_FORK_UNLINKED
        else:
            previous_id = message.persisted_message_id
            continue
        raise ValueError(
            f"The {describe_console_fork_row(message)} further down {problem}, "
            "so no message up to it can be forked."
        )


def _validate_console_fork_configuration_identity(
    configuration: ConsoleForkConfigurationSnapshot,
) -> None:
    """Reject identities persistence would normalize or refuse."""
    runtime = configuration.runtime_backend
    kind = configuration.assistant_kind
    assistant_id = configuration.assistant_id
    authority_id = configuration.assistant_authority_id
    memory_mode = configuration.persona_memory_mode
    character_id = configuration.character_id

    if runtime not in {"local", "server"}:
        raise ValueError("Fork runtime backend must be local or server.")
    if kind not in {None, "generic", "character", "persona"}:
        raise ValueError("Fork assistant kind is invalid.")
    for field_name, value in (
        ("assistant_id", assistant_id),
        ("assistant_authority_id", authority_id),
    ):
        if value is not None and (not value or value != value.strip()):
            raise ValueError(f"Fork {field_name} must be canonical nonblank text.")
        if (
            value is not None
            and len(value.encode("utf-8")) > _CONSOLE_FORK_IDENTITY_TEXT_MAX_BYTES
        ):
            raise ValueError(f"Fork {field_name} exceeds the persistence limit.")
    if character_id is not None and not 1 <= character_id <= 2**63 - 1:
        raise ValueError("Fork character_id must be a positive SQLite integer.")

    if kind is None:
        if any(
            value is not None
            for value in (assistant_id, authority_id, memory_mode, character_id)
        ):
            raise ValueError("Unscoped fork identity cannot carry assistant fields.")
        return
    if kind == "generic":
        if any(
            value is not None for value in (authority_id, memory_mode, character_id)
        ):
            raise ValueError("Generic fork identity cannot carry character authority.")
        return
    if kind == "persona":
        if assistant_id is None:
            raise ValueError("Persona fork identity requires an assistant_id.")
        if authority_id is not None or character_id is not None:
            raise ValueError("Persona fork identity cannot carry character authority.")
        if memory_mode not in {None, "read_only", "read_write"}:
            raise ValueError("Persona fork memory mode is invalid.")
        return

    if memory_mode is not None:
        raise ValueError("Character fork identity cannot carry persona memory.")
    if assistant_id is None:
        raise ValueError("Character fork identity requires an assistant_id.")
    if runtime == "local":
        if character_id is None or assistant_id != str(character_id):
            raise ValueError("Local character fork identity is not canonical.")
    elif character_id is not None:
        raise ValueError("Server character fork identity cannot carry character_id.")


def fingerprint_console_fork_configuration(
    configuration: ConsoleForkConfigurationSnapshot,
) -> str:
    """Fingerprint only the declarative configuration allowed into a fork.

    Args:
        configuration: Typed configuration captured for future fork turns.

    Returns:
        A lowercase SHA-256 hex digest.

    Raises:
        TypeError: If the value is not the narrow configuration contract.
        ValueError: If source-only notice authority or pinned prefill remains.
    """

    if type(configuration) is not ConsoleForkConfigurationSnapshot:
        raise TypeError("Expected ConsoleForkConfigurationSnapshot.")
    _require_exact_field_types(
        "Fork configuration",
        configuration,
        {
            "workspace_id": (str,),
            "runtime_backend": (str,),
            "assistant_kind": (str, type(None)),
            "assistant_id": (str, type(None)),
            "assistant_authority_id": (str, type(None)),
            "persona_memory_mode": (str, type(None)),
            "character_id": (int, type(None)),
            "character_name": (str, type(None)),
            "user_display_name_override": (str, type(None)),
            "character_system_template": (str, type(None)),
            "thinking_history_policy": (str,),
            "capture_enabled": (bool, type(None)),
            "pii_redaction_enabled": (bool, type(None)),
        },
    )
    if (
        normalize_thinking_history_policy(configuration.thinking_history_policy)
        != configuration.thinking_history_policy
    ):
        raise ValueError("Fork thinking history policy must be normalized.")
    _validate_console_fork_configuration_identity(configuration)
    if type(configuration.settings) is not ConsoleSessionSettings:
        raise TypeError("Fork settings must be ConsoleSessionSettings.")
    _require_exact_field_types(
        "Fork configuration settings",
        configuration.settings,
        {
            "provider": (str,),
            "model": (str, type(None)),
            "base_url": (str, type(None)),
            # Blank when the provider drops it (Custom OpenAI 2 has no Top P).
            "temperature": (int, float, type(None)),
            "top_p": (int, float, type(None)),
            "min_p": (int, float, type(None)),
            "top_k": (int, type(None)),
            "max_tokens": (int, type(None)),
            "seed": (int, type(None)),
            "presence_penalty": (int, float, type(None)),
            "frequency_penalty": (int, float, type(None)),
            "reasoning_effort": (str, type(None)),
            "reasoning_summary": (str, type(None)),
            "verbosity": (str, type(None)),
            "thinking_effort": (str, type(None)),
            "thinking_budget_tokens": (int, type(None)),
            "streaming": (bool,),
            "character_label": (str,),
            "system_prompt": (str, type(None)),
            "source": (str,),
            "pinned_prefill": (str, type(None)),
        },
    )
    if configuration.settings.pinned_prefill is not None:
        raise ValueError("Fork configuration must clear pinned prefill.")
    endpoint_policy = configuration.ephemeral_endpoint_policy
    if endpoint_policy is not None:
        if type(endpoint_policy) is not ConsoleEphemeralEndpointPolicy:
            raise TypeError("Fork endpoint policy must be an exact live policy.")
        _require_exact_field_types(
            "Fork endpoint policy",
            endpoint_policy,
            {
                "provider": (str,),
                "model": (str, type(None)),
                "base_url": (str,),
                "state": (ConsoleEndpointPolicyState,),
            },
        )
        if (
            configuration.settings.base_url is not None
            or endpoint_policy.provider != configuration.settings.provider
            or endpoint_policy.model != configuration.settings.model
        ):
            raise ValueError("Fork endpoint policy does not own its safe settings.")
    if type(configuration.rag_scope) not in {RagScope, type(None)}:
        raise TypeError("Fork RAG scope must be RagScope or None.")
    if configuration.rag_scope is not None:
        _require_exact_field_types(
            "Fork configuration RAG scope",
            configuration.rag_scope,
            {
                "items": (tuple,),
                "updated_at": (str,),
                "empty_is_scoped": (bool,),
            },
        )
        for item in configuration.rag_scope.items:
            if type(item) is not ScopeItem:
                raise TypeError("Fork configuration RAG items must be ScopeItem.")
            _require_exact_field_types(
                "Fork configuration RAG item",
                item,
                {"source_type": (str,), "source_id": (str,)},
            )
    if (
        type(configuration.context_policy_overrides)
        is not ConsoleContextPolicyOverrides
    ):
        raise TypeError("Fork context policy must be ConsoleContextPolicyOverrides.")
    _require_exact_field_types(
        "Fork configuration context policy",
        configuration.context_policy_overrides,
        {
            "budget_mode": (ContextBudgetMode, type(None)),
            "custom_budget_tokens": (int, type(None)),
            "compaction_mode": (ContextCompactionMode, type(None)),
            "compaction_representation": (
                ContextCompactionRepresentation,
                type(None),
            ),
            "trigger_ratio": (int, float, type(None)),
            "target_ratio": (int, float, type(None)),
            "summary_max_tokens": (int, type(None)),
            "failure_behavior": (CompactionFailureBehavior, type(None)),
            "carry_forward_mode": (ContextCarryForwardMode, type(None)),
        },
    )
    if type(configuration.library_policy) is not ConsoleLibraryPolicyCandidate:
        raise TypeError("Fork library policy must be ConsoleLibraryPolicyCandidate.")
    _require_exact_field_types(
        "Fork configuration library policy",
        configuration.library_policy,
        {
            "auto_retrieve": (ConsoleAutoRetrieve,),
            "assistant_access": (ConsoleAssistantLibraryAccess,),
        },
    )
    if type(configuration.speech_preferences) is not ConsoleSpeechPreferences:
        raise TypeError("Fork speech preferences must be ConsoleSpeechPreferences.")
    _require_exact_field_types(
        "Fork configuration speech preferences",
        configuration.speech_preferences,
        {
            "auto_speak": (bool,),
            "paused": (bool,),
            "consent_destination": (str, type(None)),
            "consent_version": (int,),
        },
    )
    project_state = configuration.project_instruction_state
    if type(project_state) is not ProjectInstructionControlState:
        raise TypeError(
            "Fork project instructions must be ProjectInstructionControlState."
        )
    if project_state.project_instruction_notice_key is not None:
        raise ValueError("Fork configuration must clear source notice authority.")
    project_state = sanitize_fork_project_instruction_state(project_state)
    tool_overrides = configuration.tool_overrides
    if type(tool_overrides) is not ConsoleSessionToolOverrides:
        raise TypeError("Fork tool overrides must be ConsoleSessionToolOverrides.")
    if (
        type(tool_overrides.disabled_tools) is not frozenset
        or any(
            not is_valid_canonical_tool_id(tool_id)
            for tool_id in tool_overrides.disabled_tools
        )
        or type(tool_overrides.revision) is not int
        or tool_overrides.revision < 0
        or type(tool_overrides.read_status) is not ToolOverrideReadStatus
        or tool_overrides.blocks_send
    ):
        raise ValueError("Fork tool overrides are corrupt or unavailable.")

    settings = configuration.settings
    rag_scope = configuration.rag_scope
    payload = {
        "workspace_id": configuration.workspace_id,
        "settings": {
            "provider": settings.provider,
            "model": settings.model,
            "base_url": settings.base_url,
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "min_p": settings.min_p,
            "top_k": settings.top_k,
            "max_tokens": settings.max_tokens,
            "seed": settings.seed,
            "presence_penalty": settings.presence_penalty,
            "frequency_penalty": settings.frequency_penalty,
            "reasoning_effort": settings.reasoning_effort,
            "reasoning_summary": settings.reasoning_summary,
            "verbosity": settings.verbosity,
            "thinking_effort": settings.thinking_effort,
            "thinking_budget_tokens": settings.thinking_budget_tokens,
            "streaming": settings.streaming,
            "character_label": settings.character_label,
            "system_prompt": settings.system_prompt,
            "source": settings.source,
            "pinned_prefill": None,
        },
        "ephemeral_endpoint_policy": (
            None
            if endpoint_policy is None
            else {
                "provider": endpoint_policy.provider,
                "model": endpoint_policy.model,
                "base_url": endpoint_policy.base_url,
                "state": endpoint_policy.state.value,
            }
        ),
        "rag_scope": (
            None
            if rag_scope is None
            else {
                "items": [
                    {
                        "source_type": item.source_type,
                        "source_id": item.source_id,
                    }
                    for item in rag_scope.items
                ],
                "updated_at": rag_scope.updated_at,
                "empty_is_scoped": rag_scope.empty_is_scoped,
            }
        ),
        "context_policy_overrides": configuration.context_policy_overrides.to_dict(),
        "library_policy": {
            "auto_retrieve": configuration.library_policy.auto_retrieve.value,
            "assistant_access": configuration.library_policy.assistant_access.value,
        },
        "runtime_backend": configuration.runtime_backend,
        "assistant_kind": configuration.assistant_kind,
        "assistant_id": configuration.assistant_id,
        "assistant_authority_id": configuration.assistant_authority_id,
        "persona_memory_mode": configuration.persona_memory_mode,
        "character_id": configuration.character_id,
        "character_name": configuration.character_name,
        "user_display_name_override": configuration.user_display_name_override,
        "character_system_template": configuration.character_system_template,
        "thinking_history_policy": configuration.thinking_history_policy,
        "speech_preferences": {
            "auto_speak": configuration.speech_preferences.auto_speak,
            "paused": configuration.speech_preferences.paused,
            "consent_destination": configuration.speech_preferences.consent_destination,
            "consent_version": configuration.speech_preferences.consent_version,
        },
        "project_instruction_state": {
            "project_instructions_enabled": project_state.project_instructions_enabled,
            "working_folder_binding_id": project_state.working_folder_binding_id,
            "working_folder_locator_fingerprint": (
                project_state.working_folder_locator_fingerprint
            ),
            "project_instruction_notice_key": None,
        },
        "tool_overrides": {
            "disabled_tools": sorted(tool_overrides.disabled_tools),
            "revision": tool_overrides.revision,
            "read_status": tool_overrides.read_status.value,
        },
        "capture_enabled": configuration.capture_enabled,
        "pii_redaction_enabled": configuration.pii_redaction_enabled,
    }
    return _fingerprint_console_fork_payload("configuration", payload)


def fingerprint_console_fork_image_selection(
    image_selection: ConsoleForkImageSelectionFence,
) -> str:
    """Fingerprint one allowlisted generated-image selection fence."""

    if type(image_selection) is not ConsoleForkImageSelectionFence:
        raise TypeError("Expected ConsoleForkImageSelectionFence.")
    _require_exact_field_types(
        "Fork image selection",
        image_selection,
        {
            "native_message_id": (str,),
            "selected_position": (int,),
            "browse_revision": (int,),
            "attachment_meta_fingerprint": (str,),
        },
    )
    return _fingerprint_console_fork_payload(
        "image-selection",
        {
            "native_message_id": image_selection.native_message_id,
            "selected_position": image_selection.selected_position,
            "browse_revision": image_selection.browse_revision,
            "attachment_meta_fingerprint": (
                image_selection.attachment_meta_fingerprint
            ),
        },
    )


def fingerprint_console_fork_selected_image(
    attachment: MessageAttachment | ConsoleForkProjectedAttachment,
    metadata: GenerationVariantMeta | ConsoleForkProjectedGeneration,
) -> str:
    """Fingerprint one selected image and its matching canonical provenance.

    Ownership and position are deliberately excluded: the surrounding fence
    carries the source position, while fork projection rebases the selected
    attachment under a fresh owner at position zero.
    """

    if type(attachment) not in {MessageAttachment, ConsoleForkProjectedAttachment}:
        raise TypeError("Fork selected image attachment is invalid.")
    if type(attachment.display_name) is not str:
        raise ValueError("Fork selected image attachment is unavailable.")
    validate_console_fork_image_payload(attachment.data, attachment.mime_type)
    if type(metadata) not in {GenerationVariantMeta, ConsoleForkProjectedGeneration}:
        raise TypeError("Fork selected image generation metadata is invalid.")
    if (
        type(metadata.prompt) is not str
        or type(metadata.negative_prompt) is not str
        or type(metadata.backend) is not str
        or not metadata.backend
        or type(metadata.model) not in {str, type(None)}
        or type(metadata.seed) not in {int, type(None)}
        or type(metadata.style) not in {str, type(None)}
    ):
        raise ValueError("Fork selected image generation metadata is unavailable.")
    if type(metadata) is GenerationVariantMeta:
        if type(metadata.params) is not dict:
            raise ValueError("Fork selected image generation metadata is unavailable.")
        params = metadata.params
    else:
        if type(metadata.params_json) is not str:
            raise ValueError("Fork selected image generation metadata is unavailable.")
        try:
            params = json.loads(metadata.params_json)
        except (TypeError, ValueError):
            raise ValueError(
                "Fork selected image generation metadata is unavailable."
            ) from None
        if type(params) is not dict:
            raise ValueError("Fork selected image generation metadata is unavailable.")
    return _fingerprint_console_fork_payload(
        "selected-image",
        {
            "data_sha256": hashlib.sha256(attachment.data).hexdigest(),
            "mime_type": attachment.mime_type,
            "display_name": attachment.display_name,
            "generation": {
                "prompt": metadata.prompt,
                "negative_prompt": metadata.negative_prompt,
                "backend": metadata.backend,
                "model": metadata.model,
                "seed": metadata.seed,
                "style": metadata.style,
                "params": params,
            },
        },
    )


def validate_console_fork_image_payload(data: bytes, declared_mime: str) -> str:
    """Decode one bounded provider-safe image and confirm its declared MIME."""

    if (
        type(data) is not bytes
        or not data
        or len(data) > MAX_IMAGE_BYTES
        or type(declared_mime) is not str
    ):
        raise ValueError("Fork image payload is unavailable.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", PILImage.DecompressionBombWarning)
            with PILImage.open(BytesIO(data)) as probe:
                detected_mime = PAYLOAD_FORMAT_MIME.get((probe.format or "").upper())
                probe.verify()
            with PILImage.open(BytesIO(data)) as decoded:
                decoded.load()
    except Exception as exc:
        raise ValueError("Fork image payload is unavailable.") from exc
    if detected_mime is None or detected_mime != declared_mime:
        raise ValueError("Fork image payload MIME is unavailable.")
    return detected_mime


def _fingerprint_console_fork_payload(purpose: str, payload: object) -> str:
    """Hash one internal allowlisted payload as bounded canonical JSON."""

    _validate_canonical_json(payload)
    try:
        canonical = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except ValueError as exc:
        raise TypeError("Fork fingerprint payload must be canonical JSON.") from exc
    if len(canonical) > CONSOLE_FORK_FINGERPRINT_JSON_MAX_BYTES:
        raise ValueError("Fork fingerprint payload must remain bounded.")
    return hashlib.sha256(
        _CONSOLE_FORK_FINGERPRINT_DOMAIN + purpose.encode("ascii") + b"\0" + canonical
    ).hexdigest()


def _require_exact_field_types(
    contract: str,
    value: object,
    field_types: dict[str, tuple[type, ...]],
) -> None:
    """Reject containers and bool-as-int values in typed fingerprint leaves."""

    for field_name, allowed_types in field_types.items():
        if type(getattr(value, field_name)) not in allowed_types:
            raise TypeError(f"{contract} {field_name} has an invalid type.")


def _validate_canonical_json(value: object) -> None:
    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_canonical_json(item)
        return
    if isinstance(value, dict) and all(type(key) is str for key in value):
        for item in value.values():
            _validate_canonical_json(item)
        return
    raise TypeError("Fork fingerprint payload must be canonical JSON.")


def console_fork_message_state_is_eligible(role: object, status: object) -> bool:
    """Check canonical role and settled status without changing the source."""

    if type(role) is not ConsoleMessageRole or type(status) is not str:
        return False
    if role is ConsoleMessageRole.USER:
        return status == "complete"
    return role is ConsoleMessageRole.ASSISTANT and status in {
        "complete",
        "stopped",
        "failed",
    }


def console_fork_visible_selection(
    message: ConsoleChatMessage,
) -> tuple[str, str | None]:
    """Read the canonical visible text and selected variant identity.

    Args:
        message: Console message whose visible content and variant are selected.

    Returns:
        The visible text and selected variant ID, or None for the ID when the
        message has no variants.

    Raises:
        ValueError: Content is not a string, the current variant is unavailable,
            or the variant has an empty or non-string ID, non-string content,
            or content that differs from the visible message.
    """

    if type(message.content) is not str:
        raise ValueError("Console fork message content is unavailable.")
    variants = message.variants
    if variants is None:
        return message.content, None
    try:
        current = variants.current
    except (AttributeError, IndexError):
        raise ValueError("Console fork text selection is unavailable.") from None
    if (
        type(current.id) is not str
        or not current.id
        or type(current.content) is not str
        or current.content != message.content
    ):
        raise ValueError("Console fork text selection is unavailable.")
    return current.content, current.id


def fingerprint_console_fork_attachments(
    attachments: Sequence[MessageAttachment | ConsoleForkProjectedAttachment],
    generation: Sequence[GenerationVariantMeta | ConsoleForkProjectedGeneration],
) -> str:
    """Validate and fingerprint ordered borrowed attachments and generation metadata."""

    payload: list[dict[str, object]] = []
    if generation and len(generation) != len(attachments):
        raise ValueError("Console fork generation metadata is unavailable.")
    for index, attachment in enumerate(attachments):
        if (
            type(attachment) not in {MessageAttachment, ConsoleForkProjectedAttachment}
            or type(attachment.data) is not bytes
            or not attachment.data
            or len(attachment.data) > MAX_ATTACHMENT_BYTES
            or type(attachment.mime_type) is not str
            or not attachment.mime_type
            or type(attachment.display_name) is not str
            or attachment.position != index
        ):
            raise ValueError("Console fork attachment is unavailable.")
        if attachment.mime_type.startswith("image/") or generation:
            validate_console_fork_image_payload(
                attachment.data,
                attachment.mime_type,
            )
        metadata = generation[index] if index < len(generation) else None
        metadata_payload: dict[str, object] | None = None
        if metadata is not None:
            if (
                type(metadata)
                not in {GenerationVariantMeta, ConsoleForkProjectedGeneration}
                or type(metadata.prompt) is not str
                or type(metadata.negative_prompt) is not str
                or type(metadata.backend) is not str
                or type(metadata.model) not in {str, type(None)}
                or type(metadata.seed) not in {int, type(None)}
                or type(metadata.style) not in {str, type(None)}
            ):
                raise ValueError("Console fork generation metadata is unavailable.")
            if type(metadata) is GenerationVariantMeta:
                if type(metadata.params) is not dict:
                    raise ValueError("Console fork generation metadata is unavailable.")
                try:
                    params_json = json.dumps(
                        metadata.params,
                        allow_nan=False,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                except (TypeError, ValueError):
                    raise ValueError(
                        "Console fork generation metadata is unavailable."
                    ) from None
            elif (
                type(metadata) is ConsoleForkProjectedGeneration
                and metadata.position == index
                and type(metadata.params_json) is str
            ):
                params_json = metadata.params_json
            else:
                raise ValueError("Console fork generation metadata is unavailable.")
            metadata_payload = {
                "prompt": metadata.prompt,
                "negative_prompt": metadata.negative_prompt,
                "backend": metadata.backend,
                "model": metadata.model,
                "seed": metadata.seed,
                "style": metadata.style,
                "params_json": params_json,
            }
        payload.append(
            {
                "position": attachment.position,
                "data_sha256": hashlib.sha256(attachment.data).hexdigest(),
                "mime_type": attachment.mime_type,
                "display_name": attachment.display_name,
                "generation": metadata_payload,
            }
        )
    canonical = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(b"console-fork-attachments-v1\0" + canonical).hexdigest()


def validate_console_fork_image_selections(
    nodes: Mapping[str, ConsoleChatMessage],
    prefix: Sequence[str],
    selections: Sequence[ConsoleForkImageSelectionFence],
) -> bool:
    """Compare borrowed image selections with their canonical source fingerprints."""

    generated_ids = {
        native_id for native_id in prefix if nodes[native_id].generation_metadata
    }
    if (
        any(
            nodes[native_id].role is not ConsoleMessageRole.ASSISTANT
            for native_id in generated_ids
        )
        or len(selections) != len(generated_ids)
        or any(type(item) is not ConsoleForkImageSelectionFence for item in selections)
        or len(selections) != len({item.native_message_id for item in selections})
        or {item.native_message_id for item in selections} != generated_ids
    ):
        return False
    try:
        for item in selections:
            message = nodes[item.native_message_id]
            if (
                type(item.selected_position) is not int
                or item.selected_position < 0
                or type(item.browse_revision) is not int
                or item.browse_revision < 0
                or item.selected_position >= len(message.attachments)
                or item.selected_position >= len(message.generation_metadata)
                or fingerprint_console_fork_selected_image(
                    message.attachments[item.selected_position],
                    message.generation_metadata[item.selected_position],
                )
                != item.attachment_meta_fingerprint
            ):
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def fingerprint_console_fork_video(video: VideoGenerationMetadata) -> str:
    """Validate and fingerprint canonical video regeneration metadata."""

    from tldw_chatbook.Video_Generation.video_metadata import VideoGenerationMetadata

    if type(video) is not VideoGenerationMetadata:
        raise ValueError("Console fork video metadata is unavailable.")
    text_fields = (
        video.name,
        video.prompt,
        video.negative_prompt,
        video.backend,
        video.container,
    )
    optional_text = (video.model, video.ratio, video.source_image_message_id)
    numeric = (video.duration_seconds, video.fps)
    integer = (video.seed, video.width, video.height)
    if (
        any(type(value) is not str for value in text_fields)
        or not video.name
        or not video.backend
        or any(type(value) not in {str, type(None)} for value in optional_text)
        or any(type(value) not in {int, float, type(None)} for value in numeric)
        or any(type(value) not in {int, type(None)} for value in integer)
        or any(value is not None and not math.isfinite(value) for value in numeric)
        or type(video.is_unavailable_tombstone) is not bool
    ):
        raise ValueError("Console fork video metadata is unavailable.")
    payload = video.to_json().encode("utf-8")
    if len(payload) > CONSOLE_FORK_FINGERPRINT_JSON_MAX_BYTES:
        raise ValueError("Console fork video metadata is unavailable.")
    return hashlib.sha256(b"console-fork-video-v1\0" + payload).hexdigest()


def project_console_fork_message(
    source: ConsoleChatMessage,
    entry: ConsoleForkLineageFence,
    *,
    target_native: str,
    target_persisted: str | None,
    target_turn: str | None,
    target_variant: str | None,
    previous_native: str | None,
    previous_persisted: str | None,
    durable: bool,
    selection: ConsoleForkImageSelectionFence | None,
    projected_image_ids: Mapping[str, str],
    fingerprint_video: Callable[[VideoGenerationMetadata], str],
) -> tuple[ConsoleForkProjectedMessage, bool]:
    """Project one borrowed source into immutable values with allocated identities.

    The caller owns identity allocation, append order and image-alias updates.
    This function only reads the source, lineage and aliases; fingerprint_video
    resolves through the caller at invocation time."""

    attachments: list[ConsoleForkProjectedAttachment] = []
    generation_rows: list[ConsoleForkProjectedGeneration] = []
    message_has_image = False
    source_positions = (
        (selection.selected_position,)
        if selection is not None
        else tuple(range(len(source.attachments)))
    )
    for target_position, source_position in enumerate(source_positions):
        attachment = source.attachments[source_position]
        if (
            type(attachment.data) is not bytes
            or not attachment.data
            or len(attachment.data) > MAX_ATTACHMENT_BYTES
            or type(attachment.mime_type) is not str
            or not attachment.mime_type
            or type(attachment.display_name) is not str
        ):
            raise ValueError("Fork attachment bytes are unavailable.")
        if attachment.mime_type.startswith("image/"):
            validate_console_fork_image_payload(
                attachment.data,
                attachment.mime_type,
            )
            message_has_image = True
        attachments.append(
            ConsoleForkProjectedAttachment(
                owner_native_message_id=target_native,
                owner_persisted_message_id=target_persisted,
                position=target_position,
                data=bytes(attachment.data),
                mime_type=attachment.mime_type,
                display_name=attachment.display_name,
            )
        )
        if source_position < len(source.generation_metadata):
            metadata = source.generation_metadata[source_position]
            generation_rows.append(
                ConsoleForkProjectedGeneration(
                    owner_native_message_id=target_native,
                    owner_persisted_message_id=target_persisted,
                    position=target_position,
                    prompt=metadata.prompt,
                    negative_prompt=metadata.negative_prompt,
                    backend=metadata.backend,
                    model=metadata.model,
                    seed=metadata.seed,
                    style=metadata.style,
                    params_json=json.dumps(
                        metadata.params,
                        allow_nan=False,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                )
            )
    video_tombstone: ConsoleForkProjectedVideoTombstone | None = None
    if source.video_metadata is not None:
        video = source.video_metadata
        source_image_target = projected_image_ids.get(
            video.source_image_message_id or ""
        )
        video_tombstone = ConsoleForkProjectedVideoTombstone(
            owner_native_message_id=target_native,
            owner_persisted_message_id=target_persisted,
            source_fingerprint=fingerprint_video(video),
            prompt=video.prompt,
            negative_prompt=video.negative_prompt,
            backend=video.backend,
            model=video.model,
            seed=video.seed,
            duration_seconds=video.duration_seconds,
            fps=video.fps,
            width=video.width,
            height=video.height,
            ratio=video.ratio,
            source_image_message_id=source_image_target,
            container=video.container,
        )
    projected_message = ConsoleForkProjectedMessage(
        source_native_message_id=entry.native_message_id,
        source_persisted_message_id=(entry.persisted_message_id if durable else None),
        source_persisted_revision=(entry.persisted_revision if durable else None),
        source_persisted_content=(entry.persisted_content if durable else None),
        native_message_id=target_native,
        persisted_message_id=target_persisted,
        native_parent_id=previous_native,
        persisted_parent_id=previous_persisted,
        turn_id=target_turn,
        trace_turn_id=entry.trace_turn_id,
        visible_variant_id=target_variant,
        role=entry.role,
        status=entry.status,
        content=(
            CONSOLE_FORK_VIDEO_TOMBSTONE_CONTENT
            if video_tombstone is not None
            else entry.visible_content
        ),
        attachments=tuple(attachments),
        generation_metadata=tuple(generation_rows),
        video_tombstone=video_tombstone,
        delegated=entry.delegated,
        delegated_agent=entry.delegated_agent,
    )
    return projected_message, message_has_image


def console_fork_candidate_matches_fence(
    messages: Sequence[ConsoleForkProjectedMessage],
    lineage: Sequence[ConsoleForkLineageFence],
    *,
    native_ids: Mapping[str, str],
    persisted_ids: Mapping[str, str | None],
    turn_ids: Mapping[str, str],
    selection_by_message: Mapping[str, ConsoleForkImageSelectionFence],
    durable: bool,
    fingerprint_attachments: Callable[
        [
            Sequence[MessageAttachment | ConsoleForkProjectedAttachment],
            Sequence[GenerationVariantMeta | ConsoleForkProjectedGeneration],
        ],
        str,
    ],
) -> bool:
    """Compare immutable candidate messages with borrowed lineage and identity maps.

    The caller retains both mutable source fences and final refusal authority.
    Attachment fingerprint callbacks are invoked only when their row is reached."""

    candidate_matches_fence = len(messages) == len(lineage)
    for entry, message in zip(
        lineage,
        messages,
    ):
        candidate_matches_fence = candidate_matches_fence and (
            message.source_native_message_id == entry.native_message_id
            and message.source_persisted_message_id
            == (entry.persisted_message_id if durable else None)
            and message.source_persisted_revision
            == (entry.persisted_revision if durable else None)
            and message.source_persisted_content
            == (entry.persisted_content if durable else None)
            and message.native_message_id == native_ids[entry.native_message_id]
            and message.persisted_message_id == persisted_ids[entry.native_message_id]
            and message.native_parent_id == native_ids.get(entry.native_parent_id)
            and message.persisted_parent_id == persisted_ids.get(entry.native_parent_id)
            and message.turn_id == turn_ids.get(entry.turn_id)
            and message.trace_turn_id == entry.trace_turn_id
            and (message.visible_variant_id is None)
            == (entry.visible_variant_id is None)
            and message.role is entry.role
            and message.status == entry.status
            and message.delegated is entry.delegated
            and message.delegated_agent == entry.delegated_agent
            and message.content
            == (
                CONSOLE_FORK_VIDEO_TOMBSTONE_CONTENT
                if message.video_tombstone is not None
                else entry.visible_content
            )
        )
        if not candidate_matches_fence:
            break
        selection = selection_by_message.get(entry.native_message_id)
        if message.video_tombstone is not None:
            candidate_matches_fence = (
                message.video_tombstone.source_fingerprint
                == entry.attachment_fingerprint
            )
        elif selection is not None:
            candidate_matches_fence = (
                len(message.attachments) == 1
                and len(message.generation_metadata) == 1
                and fingerprint_console_fork_selected_image(
                    message.attachments[0],
                    message.generation_metadata[0],
                )
                == selection.attachment_meta_fingerprint
            )
        else:
            candidate_matches_fence = (
                fingerprint_attachments(
                    message.attachments,
                    message.generation_metadata,
                )
                == entry.attachment_fingerprint
            )
        if not candidate_matches_fence:
            break
    return candidate_matches_fence


def validate_console_fork_video_projection(
    message: ConsoleChatMessage,
    *,
    fingerprint_video: Callable[[VideoGenerationMetadata], str],
) -> None:
    """Validate the all-or-nothing canonical video owner projection."""

    from tldw_chatbook.Video_Generation.video_store import (
        parse_video_marker,
        video_content_marker,
    )

    if message.video_metadata is None:
        if type(message.content) is str and (
            parse_video_marker(message.content) is not None
            or message.content == CONSOLE_FORK_VIDEO_TOMBSTONE_CONTENT
        ):
            raise ValueError("Console fork video metadata is unavailable.")
        return
    if message.attachments or message.generation_metadata:
        raise ValueError("Console fork video payload is unavailable.")
    fingerprint_video(message.video_metadata)
    expected_content = (
        CONSOLE_FORK_VIDEO_TOMBSTONE_CONTENT
        if message.video_metadata.is_unavailable_tombstone
        else video_content_marker(message.video_metadata.name)
    )
    if message.content != expected_content:
        raise ValueError("Console fork video marker is unavailable.")


def _fork_conversation_kwargs(
    snapshot: ConsoleChatForkSnapshot,
    conversation_kwargs: Mapping[str, object],
) -> dict[str, object]:
    from . import chat_persistence_service as host

    configuration = snapshot.configuration
    global_scope = configuration.workspace_id == host.CONSOLE_GLOBAL_WORKSPACE_ID
    prepared: dict[str, object] = {
        "conversation_title": snapshot.title,
        "scope_type": "global" if global_scope else "workspace",
        "workspace_id": None if global_scope else configuration.workspace_id,
        "system_prompt": configuration.settings.system_prompt,
        "runtime_backend": configuration.runtime_backend,
        "assistant_kind": configuration.assistant_kind,
        "assistant_id": configuration.assistant_id,
        "assistant_authority_id": configuration.assistant_authority_id,
        "persona_memory_mode": configuration.persona_memory_mode,
        "character_id": configuration.character_id,
        "character_name": configuration.character_name,
        "speech_preferences": configuration.speech_preferences,
        "thinking_history_policy": configuration.thinking_history_policy,
    }
    if dict(conversation_kwargs) != prepared:
        raise ValueError("Console fork configuration changed.")
    metadata: dict[str, object] = {}
    serialized_settings = host.asdict(configuration.settings)
    if configuration.ephemeral_endpoint_policy is not None:
        serialized_settings.pop("base_url", None)
    metadata["console_session_settings"] = {
        "version": 1,
        **serialized_settings,
        "pinned_prefill": None,
    }
    metadata = host.merge_console_generation_settings(
        metadata,
        host.snapshot_from_session_settings(configuration.settings),
    )
    if configuration.rag_scope is not None:
        metadata["rag_scope"] = host.serialize_scope(configuration.rag_scope)
    if (
        configuration.user_display_name_override is not None
        or configuration.character_system_template is not None
    ):
        metadata = host.json.loads(
            host.merge_console_roleplay_context(
                metadata,
                host.ConsoleRoleplayContext(
                    user_name_override=(configuration.user_display_name_override),
                    character_system_template=(configuration.character_system_template),
                ),
            )
        )
    prepared["metadata"] = metadata or None
    return prepared


def fork_saved_settings_kwargs(
    snapshot: ConsoleChatForkSnapshot,
) -> dict[str, object]:
    """Return the settings a durable fork's commit wrote, as session fields.

    The next settings save compares these with the database and is refused when
    they differ. A temporary fork has saved nothing yet.
    """
    if not snapshot.durable:
        return {}
    configuration = snapshot.configuration
    return {
        "generation_durable_snapshot": snapshot_from_session_settings(
            configuration.settings
        ),
        "context_policy_durable_revision": (
            None if configuration.context_policy_overrides.is_empty else 1
        ),
    }


def _validate_console_fork_persistence_input(
    snapshot: ConsoleChatForkSnapshot,
    *,
    policy_candidate: ConsoleLibraryPolicyCandidate,
    project_context_json: str,
) -> None:
    from . import chat_persistence_service as host

    if not isinstance(snapshot, host.ConsoleChatForkSnapshot):
        raise TypeError("snapshot must be ConsoleChatForkSnapshot")
    if policy_candidate != snapshot.configuration.library_policy:
        raise ValueError("Console fork Library policy changed.")
    if project_context_json != host.encode_project_context_json(
        snapshot.configuration.project_instruction_state
    ):
        raise ValueError("Console fork project context changed.")
    if not snapshot.messages:
        raise ValueError("Console fork must contain a message.")
    durable_ids = [message.persisted_message_id for message in snapshot.messages]
    if snapshot.durable:
        if (
            not snapshot.fork_conversation_id
            or any(not message_id for message_id in durable_ids)
            or len(set(durable_ids)) != len(durable_ids)
        ):
            raise ValueError("Console fork durable identities are invalid.")
    elif snapshot.fork_conversation_id is not None or any(durable_ids):
        raise ValueError("Temporary fork cannot carry durable identities.")
    if not snapshot.durable and (
        snapshot.source_conversation_id is not None
        or snapshot.source_conversation_version is not None
        or snapshot.source_active_leaf_persisted_message_id is not None
        or snapshot.source_boundary_persisted_message_id is not None
        or snapshot.citation_links
        or any(
            message.source_persisted_message_id is not None
            or message.source_persisted_revision is not None
            or message.source_persisted_content is not None
            for message in snapshot.messages
        )
    ):
        raise ValueError("Temporary fork citation identity is invalid.")
    source_carriers = tuple(
        (
            message.source_persisted_message_id,
            message.source_persisted_revision,
            message.source_persisted_content,
        )
        for message in snapshot.messages
    )
    if snapshot.source_conversation_id is not None:
        if (
            type(snapshot.source_conversation_version) is not int
            or not snapshot.source_active_leaf_persisted_message_id
            or not snapshot.source_boundary_persisted_message_id
            or any(
                type(source_id) is not str
                or not source_id
                or type(revision) is not int
                or type(content) is not str
                for source_id, revision, content in source_carriers
            )
        ):
            raise ValueError("Console fork durable source fence is invalid.")
    elif snapshot.durable and (
        snapshot.source_conversation_version is not None
        or snapshot.source_active_leaf_persisted_message_id is not None
        or snapshot.source_boundary_persisted_message_id is not None
        or any(carrier != (None, None, None) for carrier in source_carriers)
        or snapshot.citation_links
    ):
        raise ValueError("Unsaved fork source cannot carry durable source identity.")
    expected_citations = {
        (
            message.source_persisted_message_id,
            message.source_persisted_revision,
        )
        for message in snapshot.messages
        if message.source_persisted_message_id is not None
    }
    actual_citations = {
        (link.source_persisted_message_id, link.source_revision)
        for link in snapshot.citation_links
    }
    if (
        len(actual_citations) != len(snapshot.citation_links)
        or actual_citations != expected_citations
        or any(
            link.state not in {"active_required", "unavailable", "none"}
            for link in snapshot.citation_links
        )
        or any(
            (
                link.state == "active_required"
                and (type(link.trace_id) is not str or not link.trace_id)
            )
            or (link.state != "active_required" and link.trace_id is not None)
            for link in snapshot.citation_links
        )
    ):
        raise ValueError("Console fork citation states are invalid.")
    prior_native = None
    prior_persisted = None
    image_ids: set[str] = set()
    for message in snapshot.messages:
        if message.status not in {"complete", "stopped", "failed"}:
            raise ValueError("Console fork message status is invalid.")
        if (
            message.native_parent_id != prior_native
            or message.persisted_parent_id != prior_persisted
        ):
            raise ValueError("Console fork lineage is invalid.")
        if message.video_tombstone is not None:
            if (
                message.attachments
                or message.generation_metadata
                or message.status != "complete"
                or message.content != host.CONSOLE_FORK_VIDEO_TOMBSTONE_CONTENT
                or message.video_tombstone.owner_native_message_id
                != message.native_message_id
                or message.video_tombstone.owner_persisted_message_id
                != message.persisted_message_id
                or (
                    message.video_tombstone.source_image_message_id is not None
                    and message.video_tombstone.source_image_message_id not in image_ids
                )
            ):
                raise ValueError("Console fork video tombstone is invalid.")
        if message.generation_metadata and len(message.generation_metadata) != len(
            message.attachments
        ):
            raise ValueError("Console fork generation metadata is invalid.")
        has_image = False
        for position, attachment in enumerate(message.attachments):
            if (
                attachment.owner_native_message_id != message.native_message_id
                or attachment.owner_persisted_message_id != message.persisted_message_id
                or attachment.position != position
                or type(attachment.data) is not bytes
                or not attachment.data
                or len(attachment.data) > host.MAX_ATTACHMENT_BYTES
                or type(attachment.mime_type) is not str
                or not attachment.mime_type
                or type(attachment.display_name) is not str
            ):
                raise ValueError("Console fork attachment is invalid.")
            if attachment.mime_type.startswith("image/"):
                host.validate_console_fork_image_payload(
                    attachment.data,
                    attachment.mime_type,
                )
                has_image = True
        for position, metadata in enumerate(message.generation_metadata):
            if (
                metadata.owner_native_message_id != message.native_message_id
                or metadata.owner_persisted_message_id != message.persisted_message_id
                or metadata.position != position
                or not has_image
            ):
                raise ValueError("Console fork generation metadata is invalid.")
            try:
                host.fingerprint_console_fork_selected_image(
                    message.attachments[position],
                    metadata,
                )
            except (TypeError, ValueError):
                raise ValueError(
                    "Console fork generation metadata is invalid."
                ) from None
        if has_image:
            image_id = (
                message.persisted_message_id
                if snapshot.durable
                else message.native_message_id
            )
            if image_id is None:
                raise ValueError("Console fork image identity is invalid.")
            image_ids.add(image_id)
        prior_native = message.native_message_id
        prior_persisted = message.persisted_message_id
