"""Pure Console-native chat state contracts."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection, KeysView
from dataclasses import dataclass, field, fields, replace
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from tldw_chatbook.Agents.agent_models import ConsoleSubmissionOrigin as ConsoleSubmissionOrigin
from tldw_chatbook.Chat.console_endpoint_provenance import (
    ConsoleEndpointProvenance,
)
from tldw_chatbook.Utils.input_validation import StrictJSONError, strict_json_loads

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_approval_feedback import ApprovalFeedback
    from tldw_chatbook.Chat.console_dispatch_checkpoint import (
        ConsoleDispatchCheckpoint,
    )
    from tldw_chatbook.Chat.console_exchange_capture import ExchangeCapture
    from tldw_chatbook.Chat.message_metadata import MessageMetadata
    from tldw_chatbook.Provider_Contract.provider_continuation import ProviderContinuationCheckpoint
    from tldw_chatbook.Chat.provider_usage import ProviderUsage
    from tldw_chatbook.Provider_Contract.thinking_blocks import ThinkingEnvelope
    from tldw_chatbook.Personal_Context.context_service import ProfileContextSnapshot
    from tldw_chatbook.Video_Generation.video_metadata import VideoGenerationMetadata


class ConsoleMessageRole(str, Enum):
    """Roles used by the native Console transcript."""

    USER = "user"
    ASSISTANT = "assistant"
    #: App-written rows only: command output, notices, wake and goal echoes,
    #: hook context. Fork skips them and close/quit never counts them as loss
    #: (ADR-334 §2, TASK-33628.16), so the only copy of user text never goes here.
    SYSTEM = "system"
    TOOL = "tool"


class ConsoleRunStatus(str, Enum):
    """Lifecycle states for a Console send or recovery run."""

    IDLE = "idle"
    VALIDATING = "validating"
    STREAMING = "streaming"
    CHECKING_CITATIONS = "checking_citations"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    STOPPED = "stopped"
    FAILED = "failed"
    RETRYING = "retrying"


#: Console selection phase 3: run statuses during which an agent run counts
#: as active for selection review feedback -- Request changes / LGTM arm
#: (feedback queues behind the run via the prompt-queue seam); anything
#: else leaves those two menu actions gated (Comment never gates).
#: Single source of truth: both consumers derive from this set -- the
#: transcript's selection gating (a string frozenset of the values) and
#: the screen's active-run constant (used for the transcript poll timer,
#: the sub-agent badge cache, and the same feedback gating). New active
#: statuses must be added here, never at a consumer.
FEEDBACK_ACTIVE_RUN_STATUSES: frozenset["ConsoleRunStatus"] = frozenset(
    {
        ConsoleRunStatus.VALIDATING,
        ConsoleRunStatus.STREAMING,
        ConsoleRunStatus.CHECKING_CITATIONS,
        ConsoleRunStatus.RETRYING,
    }
)


@dataclass(frozen=True, slots=True)
class ConsoleQueuedAcceptanceEvent:
    """Content-free notice that one claimed queue entry became a real turn."""

    session_id: str
    entry_id: str


@dataclass(frozen=True, slots=True)
class ConsoleControllerActivity:
    """Single content-free lifecycle projection for Console fleet consumers."""

    session_id: str
    occupies_slot: bool
    preparing_before_acceptance: bool
    accepted_live_turn: bool
    needs_approval: bool
    queued_count: int
    queue_paused: bool
    terminal_notification_eligible: bool
    agent_handoff_status: str = ""

    @property
    def has_queued_work(self) -> bool:
        """Return whether queue-owned future work controls this session."""

        return self.queued_count > 0


@dataclass(frozen=True, slots=True)
class ConsoleLifecycleImpact:
    """Revisioned, content-free loss impact derived from Console activity."""

    revision: int
    live_run_count: int
    queued_session_count: int
    unsent_prompt_count: int
    delegated_child_count: int = 0

    @property
    def has_loss_risk(self) -> bool:
        """Return whether leaving would discard or cancel Console work."""

        return bool(
            self.live_run_count
            or self.queued_session_count
            or self.unsent_prompt_count
            or self.delegated_child_count
        )


@dataclass(frozen=True, slots=True)
class ConsoleSessionCloseTicket:
    """Opaque controller authorization for one two-phase session close."""

    close_id: str
    session_id: str
    conversation_id: str
    expected_revision: int
    generation: int


class ConsoleLifecycleRevisionChanged(RuntimeError):
    """Raised when destructive consent no longer matches live activity."""


class ConsoleRunMarker(str, Enum):
    """Fleet-visible run marker for a session (parallel-agents spec §6).

    Derived (never stored raw) by ``ConsoleChatController.run_marker_for``
    from a session's live run state, pending-approval flag, and unvisited
    terminal outcome. ``NONE`` is the steady state; the other four values
    are what a tab/fleet-summary glyph renders for a session that is not
    currently being viewed.
    """

    NONE = "none"
    RUNNING = "running"
    NEEDS_APPROVAL = "needs-approval"
    FINISHED_OK = "finished-ok"
    FINISHED_FAILED = "finished-failed"
    #: PR3a-2 Task 4: a background SUB-AGENT of this conversation settled
    #: after its turn had already returned, and the user has not viewed
    #: the conversation since. Deliberately distinct from FINISHED_OK/
    #: FINISHED_FAILED, which announce a TURN's unvisited outcome -- a
    #: survivor finishing is a different event (the turn it belonged to
    #: ended long ago, possibly in a previous app run: this marker is
    #: backed by the durable ``fleet_unseen`` conversation-local mark, so
    #: it survives restart where the turn markers cannot). Derived in the
    #: screen layer (the controller has no marks service); lowest
    #: precedence of the non-NONE markers -- any live or unvisited TURN
    #: state outranks it.
    SUBAGENT_UNSEEN = "subagent-unseen"


#: Glyph shown for each `ConsoleRunMarker` on Console session tabs and
#: sidebar conversation-browser rows (parallel-agents spec §6, PA-T8). NONE
#: maps to the empty string so an unmarked tab/row gets no glyph and no
#: stray leading space -- callers must guard the space themselves, e.g.
#: ``f"{glyph} {label}" if glyph else label``.
CONSOLE_RUN_MARKER_GLYPHS: dict[ConsoleRunMarker, str] = {
    ConsoleRunMarker.NONE: "",
    ConsoleRunMarker.RUNNING: "●",
    ConsoleRunMarker.NEEDS_APPROVAL: "◆",
    ConsoleRunMarker.FINISHED_OK: "✓",
    ConsoleRunMarker.FINISHED_FAILED: "✗",
    ConsoleRunMarker.SUBAGENT_UNSEEN: "◈",
}


#: Human-readable meaning for each `ConsoleRunMarker`, for tooltips that
#: decode the fleet glyph in context rather than leaving a reader to infer
#: ● / ◆ / ✓ / ✗ from shape alone (fleet-UX expert review F4, task-1233).
#: `NONE` maps to the empty string -- same "guard with `if meaning:`"
#: contract `CONSOLE_RUN_MARKER_GLYPHS` already documents for its own NONE
#: entry, so an unmarked tab/row's tooltip gets no stray suffix.
#:
#: TWIN CONSTANT -- see `CONSOLE_FLEET_MARKER_LEGEND` in
#: `tldw_chatbook/UI/Screens/chat_screen.py` (the F1 Help "Agents" section's
#: legend line, task-1232). That legend deliberately uses its OWN shorter
#: per-glyph wording ("running"/"needs approval"/"finished"/"failed") in one
#: combined scannable line, distinct from this dict's fuller in-context
#: phrasing ("agent running"/"waiting for approval"/"finished — unseen") --
#: a deliberate register split (task-1233 review round 1), not drift. If you
#: change what a glyph MEANS, update both.
CONSOLE_RUN_MARKER_MEANINGS: dict[ConsoleRunMarker, str] = {
    ConsoleRunMarker.NONE: "",
    ConsoleRunMarker.RUNNING: "agent running",
    ConsoleRunMarker.NEEDS_APPROVAL: "waiting for approval",
    ConsoleRunMarker.FINISHED_OK: "finished — unseen",
    ConsoleRunMarker.FINISHED_FAILED: "failed — unseen",
    # Deliberately "ended", not "finished": the durable mark behind this
    # marker is set for error/cancelled survivor settles too, and the
    # tooltip must not promise success the run log may contradict.
    ConsoleRunMarker.SUBAGENT_UNSEEN: "sub-agent ended in background — unseen",
}

#: How the toast for a chat that is not open ends ("Agent in <chat> ...").
#: BLOCKED is only sent when a response waits for recovery (TASK-49402).
CONSOLE_RUN_OUTCOME_VERBS: dict[ConsoleRunStatus, str] = {
    ConsoleRunStatus.COMPLETED: "finished",
    ConsoleRunStatus.FAILED: "failed",
    ConsoleRunStatus.BLOCKED: "needs you to retry or discard its response",
}

#: Reverse lookup from rendered glyph to its meaning, for callers along the
#: sidebar conversation-browser pipeline that thread the resolved glyph
#: *string* rather than the `ConsoleRunMarker` enum itself (the pipeline
#: deliberately stores glyphs so `Workspaces/conversation_browser_state.py`
#: stays free of a Chat-layer model import -- see that module's own
#: `run_marker` docstrings). The empty NONE glyph is excluded so a lookup
#: miss (no marker) and an explicit `""` marker both fall back the same way
#: via `.get(glyph, "")`.
CONSOLE_RUN_MARKER_MEANINGS_BY_GLYPH: dict[str, str] = {
    glyph: CONSOLE_RUN_MARKER_MEANINGS[marker]
    for marker, glyph in CONSOLE_RUN_MARKER_GLYPHS.items()
    if glyph
}


@dataclass(frozen=True, slots=True)
class ConsoleFleetCompletionTarget:
    """Deep-link payload for a background sub-agent completion (PR3a-2 Task 4).

    Staged on the ``HandoffChannel.CONSOLE_FLEET_COMPLETION`` single-slot
    channel by the fleet drain consumer when a survivor settles while
    Console is NOT the active screen; the next Console mount claims it and
    switches to the named conversation's session. ``conversation_id`` is
    the bridge's durable id (the persisted conversation id when the
    session was saved, the native session id otherwise), so the claimer
    matches it against both ``session.persisted_conversation_id`` and
    ``session.id``.

    Attributes:
        conversation_id: The settled conversation's durable id (required).
        session_id: The native Console session id the drain event carried,
            when known -- a faster exact match for a still-open session.
    """

    conversation_id: str
    session_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.conversation_id, str) or not isinstance(
            self.session_id, str
        ):
            raise TypeError("Console fleet completion target ids must be text")
        normalized = self.conversation_id.strip()
        if not normalized:
            raise ValueError("Console fleet completion target needs a conversation id")
        object.__setattr__(self, "conversation_id", normalized)
        object.__setattr__(self, "session_id", self.session_id.strip())


ConsoleMessageStatus = Literal[
    "complete", "pending", "streaming", "stopped", "failed", "discarded"
]
ConsoleMessageFeedback = Literal["up", "down"]
ConsoleActivityKind = Literal[
    "thinking",
    "planning",
    "tool",
    "spawn",
    "tasks",
    "changes",
    "feedback",
    "warning",
    "activity",
]
ConsoleActivityStatus = Literal[
    "starting",
    "queued",
    "running",
    "awaiting_approval",
    "timed_out",
    "success",
    "blocked",
    "denied",
    "blocked_off",
    "blocked_kill_switch",
    "failed",
    "done",
    "live",
    "stopped",
    "unavailable",
]

PROPRIETARY_THINKING_NOTICE = "Proprietary thinking obfuscated - not available"
RawCliLifecycleState = Literal[
    "starting",
    "running",
    "stopping",
    "exited",
    "timed_out",
    "cancelled",
    "cleanup_unproven",
    "failed",
]
MAX_RAW_CLI_DISPLAY_FIELD_BYTES = 4096
MAX_CONSOLE_TOOL_ARGUMENT_CHARS = 16000

_CONSOLE_ACTIVITY_KINDS = frozenset(
    {
        "thinking",
        "planning",
        "tool",
        "spawn",
        "tasks",
        "changes",
        "feedback",
        "warning",
        "activity",
    }
)
CONSOLE_ACTIVITY_STATUSES = frozenset(
    {
        "starting",
        "queued",
        "running",
        "awaiting_approval",
        "timed_out",
        "success",
        "blocked",
        "denied",
        "blocked_off",
        "blocked_kill_switch",
        "failed",
        "done",
        "live",
        "stopped",
        "unavailable",
    }
)

#: task-32279: statuses whose marker body is the refusal text sent to the
#: MODEL rather than anything a tool produced. ``blocked`` is the generic
#: member (an approval timeout, an unresolved decision); the three beside it
#: name WHO refused, which a single "blocked" word could not.
CONSOLE_ACTIVITY_REFUSAL_STATUSES = frozenset(
    {"blocked", "denied", "blocked_off", "blocked_kill_switch"}
)

#: task-32279: the one on-screen vocabulary for an activity status, shared by
#: the marker row and the plain-text transcript. Live evidence on dev: a call
#: the user had just denied by hand rendered `... · blocked` -- the same word
#: an Off entry and the kill switch produce -- so the transcript contradicted
#: the card the user had answered a second earlier. Only statuses whose
#: identifier is not already the right word need an entry here.
_CONSOLE_ACTIVITY_STATUS_WORDS: Mapping[str, str] = {
    "awaiting_approval": "Awaiting approval",
    "timed_out": "Timed out",
    "denied": "denied by you",
    "blocked_off": "blocked (Off)",
    "blocked_kill_switch": "blocked (kill switch)",
}


#: Shared decision-kind keys for pending-round registries and UI copy.
CONSOLE_PENDING_HOOK_REVIEW_KIND = "hook_review"
CONSOLE_PENDING_APPROVAL_KIND = "approval"
CONSOLE_PENDING_QUESTION_KIND = "question"
CONSOLE_PENDING_SKILL_INSTALL_KIND = "skill_install"
CONSOLE_PENDING_SKILL_SCRIPT_KIND = "skill_script"
CONSOLE_PENDING_WORKTREE_MERGE_KIND = "worktree_merge"


#: Qodo #4 (task-32345): what the run chip and the turn-activity line say
#: while an interrupt round is waiting on the user, by round KIND
#: (``console_interrupt_rounds.KIND_SETTER_ATTRS`` keys). Only the two kinds
#: whose ask is NOT a confirmation need an entry; every other kind
#: (skill-install, skill-script, worktree-merge, and any kind added later)
#: falls through to `CONSOLE_PENDING_ROUND_DEFAULT_COPY`, which is true of
#: all of them and cannot go stale when a sixth kind appears.
#:
#: Sentence-less on purpose: the run chip appends its own full stop, the
#: activity line appends " · <elapsed>".
CONSOLE_PENDING_ROUND_COPY: Mapping[str, str] = {
    CONSOLE_PENDING_APPROVAL_KIND: "Waiting for your approval",
    CONSOLE_PENDING_QUESTION_KIND: "Waiting for your answer",
}
CONSOLE_PENDING_ROUND_DEFAULT_COPY = "Waiting for your confirmation"


def console_pending_round_copy(kinds: Iterable[str] = ()) -> str:
    """Return the waiting copy for a session's outstanding round kinds.

    Precedence, when more than one kind is outstanding at once: an approval
    wins. That is the one kind the Inspector counts
    (``ConsoleInspectorState.pending_approval_count`` counts outstanding APPROVAL
    rounds), so it is the only choice that keeps the chip and the Inspector
    telling the same story -- and an approval is the heavier decision of the
    two. Otherwise a lone question asks for an answer, and anything else --
    including a mix of non-approval kinds -- asks for a confirmation.

    Args:
        kinds: The outstanding round kinds, from
            ``ConsoleChatController.pending_round_kinds``. Empty (a caller
            that cannot resolve kinds -- a partial controller double, an
            older seam) yields the approval copy, which is what every
            surface said before kinds existed.

    Returns:
        The waiting sentence, without trailing punctuation.
    """
    resolved = {str(kind) for kind in kinds}
    if not resolved or CONSOLE_PENDING_APPROVAL_KIND in resolved:
        return CONSOLE_PENDING_ROUND_COPY[CONSOLE_PENDING_APPROVAL_KIND]
    if resolved == {CONSOLE_PENDING_QUESTION_KIND}:
        return CONSOLE_PENDING_ROUND_COPY[CONSOLE_PENDING_QUESTION_KIND]
    return CONSOLE_PENDING_ROUND_DEFAULT_COPY


def console_pending_round_copy_for(controller: Any, session_id: str) -> str:
    """Resolve one session's waiting copy from a possibly-partial controller.

    The three surfaces that render this (the run chip, the mode bar's run
    status, the turn-activity line) all reach the controller late-bound and
    are driven in tests by doubles that implement only part of it, so the
    kind lookup is optional by construction: a controller without
    ``pending_round_kinds`` -- or one that raises -- falls back to the
    approval copy, which is what all three said before kinds existed.

    Args:
        controller: The ``ConsoleChatController`` (or a double).
        session_id: The viewed session.

    Returns:
        The waiting sentence, without trailing punctuation.
    """
    read = getattr(controller, "pending_round_kinds", None)
    if not callable(read):
        return console_pending_round_copy(())
    try:
        return console_pending_round_copy(read(session_id or ""))
    except Exception:  # noqa: BLE001 -- copy must never break a render
        return console_pending_round_copy(())


def console_activity_status_word(status: str) -> str:
    """Return the word one activity status shows the user.

    Args:
        status: A ``ConsoleActivityStatus`` value.

    Returns:
        The user-facing word; the status itself when it already is one.
    """
    return _CONSOLE_ACTIVITY_STATUS_WORDS.get(status, status)


CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON = (
    "Retry is unavailable because the original request cannot be rebuilt exactly. "
    "Discard, then Resend the message."
)
CONSOLE_DISPATCH_UNREADABLE_REASON = (
    "The original request could not be checked, so nothing was sent. Try again, "
    "or Discard, then Resend the message."
)
#: The chat's controller holds no request to resume for a turn whose effect
#: ledger lives, so it can neither retry nor discard the turn.
CONSOLE_DISPATCH_NOT_HELD_REASON = (
    "Chatbook no longer holds this request here, so it cannot be retried or "
    "discarded now. Restart Chatbook, then try again."
)
CONSOLE_DISPATCH_IN_FLIGHT_REASON = "Recovery action is already in progress."
CONSOLE_DISPATCH_DUPLICATE_WARNING = (
    "Retry anyway may send a duplicate request because delivery status is unknown."
)
CONSOLE_DISPATCH_DISCARDED_COPY = "Response discarded."
CONSOLE_DISPATCH_UNKNOWN_COPY = "Response delivery status is unknown."
#: TASK-33621.195: another window holds the reply's dispatch lock.
CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY = (
    "This reply is still being written in another Console window."
)
#: A checkpoint-free owner's first sentence; its transcript row reads it too.
CONSOLE_UNCONFIRMED_ACCEPTED_COPY = (
    "Response was accepted but its delivery wasn't confirmed."
)
CONSOLE_UNCONFIRMED_STARTED_COPY = (
    "Response delivery status is unknown; it may have reached the provider."
)
#: Shared kind for chat-creation registration and Close consequences.
CONSOLE_PENDING_CHAT_CREATE_KIND = "chat_create"

CONSOLE_SESSION_CLOSE_RECOVERY_REFUSAL = (
    "Close cleanup needs recovery. Restart the app before closing this tab."
)
CONSOLE_EPHEMERAL_PROMOTION_BLOCK_COPY = (
    "Finish or discard the pending turn before saving."
)


class ConsoleDispatchRecoveryActionId(str, Enum):
    """Explicit actions available for a device-local dispatch owner."""

    RETRY_RESPONSE = "retry_response"
    RETRY_ANYWAY = "retry_anyway"
    DISCARD = "discard"
    #: The card's Retry with the Ask hold's answer, offered once a Retry has
    #: stopped at the compaction threshold (TASK-46522; presented only).
    SEND_UNCOMPACTED = "send_uncompacted"


class ConsoleDispatchRecoveryKind(str, Enum):
    """Bounded loader and runtime outcomes for one assistant owner."""

    ACCEPTED = "accepted"
    DISPATCH_STARTED = "dispatch_started"
    EPHEMERAL_ACCEPTED = "ephemeral_accepted"
    EPHEMERAL_DISPATCH_STARTED = "ephemeral_dispatch_started"
    # REMOTE_* = no local checkpoint; this device's own rows too (TASK-33621.30).
    REMOTE_ACCEPTED = "remote_accepted"
    REMOTE_DISPATCH_STARTED = "remote_dispatch_started"
    CONTINUATION = "continuation"
    QUARANTINED = "quarantined"


@dataclass(frozen=True, slots=True)
class ConsoleDispatchRecoveryAction:
    """Literal, UI-neutral action state for dispatch recovery."""

    action_id: ConsoleDispatchRecoveryActionId
    label: str
    enabled: bool
    disabled_reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.action_id, ConsoleDispatchRecoveryActionId):
            raise TypeError("action_id must be a ConsoleDispatchRecoveryActionId")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("recovery action label must be non-empty text")
        if type(self.enabled) is not bool:
            raise TypeError("recovery action enabled must be a bool")
        if not isinstance(self.disabled_reason, str):
            raise TypeError("recovery action disabled_reason must be text")
        if self.enabled and self.disabled_reason:
            raise ValueError("enabled recovery actions cannot have a disabled reason")


@dataclass(frozen=True, slots=True)
class ConsoleDispatchRecoveryState:
    """One body-free, app-lifetime recovery projection for an assistant."""

    kind: ConsoleDispatchRecoveryKind
    assistant_message_id: str
    conversation_id: str
    visible_copy: str
    actions: tuple[ConsoleDispatchRecoveryAction, ...]
    warning: str = ""
    error_code: str | None = None
    checkpoint: "ConsoleDispatchCheckpoint | None" = field(
        default=None,
        repr=False,
    )
    queue_entry_id: str | None = None
    preparation_id: str | None = None
    in_flight: bool = False
    runtime_active: bool = False
    recovery_needed: bool = True
    #: TASK-33621.195: another window holds this reply's dispatch lock.
    held_elsewhere: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ConsoleDispatchRecoveryKind):
            raise TypeError("kind must be a ConsoleDispatchRecoveryKind")
        if not isinstance(self.assistant_message_id, str):
            raise TypeError("assistant_message_id must be text")
        if not isinstance(self.conversation_id, str):
            raise TypeError("conversation_id must be text")
        if not isinstance(self.visible_copy, str) or not self.visible_copy:
            raise ValueError("recovery visible_copy must be non-empty text")
        if type(self.actions) is not tuple or any(
            not isinstance(action, ConsoleDispatchRecoveryAction)
            for action in self.actions
        ):
            raise TypeError("actions must contain recovery actions")
        if not isinstance(self.warning, str):
            raise TypeError("warning must be text")
        if type(self.in_flight) is not bool:
            raise TypeError("in_flight must be a bool")
        if type(self.runtime_active) is not bool:
            raise TypeError("runtime_active must be a bool")
        if type(self.recovery_needed) is not bool:
            raise TypeError("recovery_needed must be a bool")
        if self.error_code is not None and (
            not isinstance(self.error_code, str)
            or not self.error_code
            or len(self.error_code) > 64
        ):
            raise ValueError("recovery error_code is invalid")

    @property
    def reconstructable(self) -> bool:
        """Whether a Retry rebuilds this owner's request exactly."""

        truth = getattr(self.checkpoint, "reconstructability", None)
        return bool(
            truth is not None
            and truth.attachments_reconstructable
            and truth.evidence_reconstructable
            and truth.prefill_reconstructable
        )

    def with_in_flight(self, in_flight: bool) -> "ConsoleDispatchRecoveryState":
        """Return an exact action-disabled/enabled projection for one intent."""

        if type(in_flight) is not bool:
            raise TypeError("in_flight must be a bool")
        if in_flight == self.in_flight:
            return self
        actions = tuple(
            replace(
                action,
                enabled=False,
                disabled_reason=CONSOLE_DISPATCH_IN_FLIGHT_REASON,
            )
            for action in self.actions
        )
        if not in_flight:
            if (
                self.kind is ConsoleDispatchRecoveryKind.QUARANTINED
                and self.error_code == "imported_history"
                and self.checkpoint is not None
                and len(self.actions) == 1
                and self.actions[0].action_id is ConsoleDispatchRecoveryActionId.DISCARD
            ):
                # Restore only the action offered by the validated native owner.
                # The actual mutation rereads receipt/identity/version evidence.
                actions = (replace(self.actions[0], enabled=True, disabled_reason=""),)
            else:
                actions = _console_dispatch_actions(
                    self.kind,
                    reconstructable=self.reconstructable,
                    in_flight=False,
                    held_elsewhere=self.held_elsewhere,
                )
        return replace(self, actions=actions, in_flight=in_flight)

    def with_runtime_truth(
        self,
        *,
        runtime_active: bool,
        recovery_needed: bool,
    ) -> "ConsoleDispatchRecoveryState":
        """Return the same owner with explicit runtime/recovery truth."""

        if type(runtime_active) is not bool or type(recovery_needed) is not bool:
            raise TypeError("dispatch runtime truth must be bools")
        return replace(
            self,
            runtime_active=runtime_active,
            recovery_needed=recovery_needed,
        )


def _console_dispatch_actions(
    kind: ConsoleDispatchRecoveryKind,
    *,
    reconstructable: bool,
    in_flight: bool,
    held_elsewhere: bool = False,
) -> tuple[ConsoleDispatchRecoveryAction, ...]:
    if kind not in {
        ConsoleDispatchRecoveryKind.ACCEPTED,
        ConsoleDispatchRecoveryKind.DISPATCH_STARTED,
        ConsoleDispatchRecoveryKind.EPHEMERAL_ACCEPTED,
        ConsoleDispatchRecoveryKind.EPHEMERAL_DISPATCH_STARTED,
    }:
        return ()
    started = kind in {
        ConsoleDispatchRecoveryKind.DISPATCH_STARTED,
        ConsoleDispatchRecoveryKind.EPHEMERAL_DISPATCH_STARTED,
    }
    retry_id = (
        ConsoleDispatchRecoveryActionId.RETRY_ANYWAY
        if started
        else ConsoleDispatchRecoveryActionId.RETRY_RESPONSE
    )
    retry_enabled = reconstructable and not in_flight and not held_elsewhere
    retry_reason = ""
    if in_flight:
        retry_reason = CONSOLE_DISPATCH_IN_FLIGHT_REASON
    elif held_elsewhere:
        retry_reason = CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY
    elif not reconstructable:
        retry_reason = CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON
    discard_enabled = not in_flight and not held_elsewhere
    return (
        ConsoleDispatchRecoveryAction(
            retry_id,
            "Retry anyway" if started else "Retry response",
            retry_enabled,
            retry_reason,
        ),
        ConsoleDispatchRecoveryAction(
            ConsoleDispatchRecoveryActionId.DISCARD,
            "Discard",
            discard_enabled,
            ""
            if discard_enabled
            else CONSOLE_DISPATCH_IN_FLIGHT_REASON
            if in_flight
            else CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY,
        ),
    )


def console_dispatch_recovery_held_elsewhere(
    recovery: ConsoleDispatchRecoveryState,
) -> ConsoleDispatchRecoveryState:
    """Present an owner whose dispatch lock another window holds (TASK-33621.195).

    Retry and Discard are both disabled and the card says why; the owner still
    needs recovery here, so it keeps blocking a new send (AC#8).
    """
    return replace(
        recovery,
        visible_copy=CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY,
        warning="",
        actions=_console_dispatch_actions(
            recovery.kind,
            reconstructable=True,
            in_flight=False,
            held_elsewhere=True,
        ),
        in_flight=False,
        held_elsewhere=True,
    )


def console_dispatch_recovery_from_checkpoint(
    checkpoint: "ConsoleDispatchCheckpoint",
    *,
    ephemeral: bool = False,
    in_flight: bool = False,
) -> ConsoleDispatchRecoveryState:
    """Derive exact local actions from one validated dispatch owner."""

    from tldw_chatbook.Chat.console_dispatch_checkpoint import (
        ConsoleDispatchCheckpoint,
        ConsoleDispatchCheckpointState,
    )

    if not isinstance(checkpoint, ConsoleDispatchCheckpoint):
        raise TypeError("checkpoint must be a ConsoleDispatchCheckpoint")
    started = checkpoint.state is ConsoleDispatchCheckpointState.DISPATCH_STARTED
    if ephemeral:
        kind = (
            ConsoleDispatchRecoveryKind.EPHEMERAL_DISPATCH_STARTED
            if started
            else ConsoleDispatchRecoveryKind.EPHEMERAL_ACCEPTED
        )
    else:
        kind = (
            ConsoleDispatchRecoveryKind.DISPATCH_STARTED
            if started
            else ConsoleDispatchRecoveryKind.ACCEPTED
        )
    truth = checkpoint.reconstructability
    reconstructable = bool(
        truth.attachments_reconstructable
        and truth.evidence_reconstructable
        and truth.prefill_reconstructable
    )
    return ConsoleDispatchRecoveryState(
        kind=kind,
        assistant_message_id=checkpoint.assistant_message_id,
        conversation_id=checkpoint.conversation_id,
        visible_copy=(
            # TASK-33621.6 AC#3: this owner is this device's own send, so
            # its copy names no device (nor, since TASK-33621.30, REMOTE_*'s).
            CONSOLE_DISPATCH_UNKNOWN_COPY
            if started
            else "Response accepted; waiting for dispatch."
        ),
        warning=CONSOLE_DISPATCH_DUPLICATE_WARNING if started else "",
        actions=_console_dispatch_actions(
            kind,
            reconstructable=reconstructable,
            in_flight=in_flight,
        ),
        checkpoint=checkpoint,
        queue_entry_id=checkpoint.queue_entry_id,
        preparation_id=checkpoint.preparation_id,
        in_flight=in_flight,
    )


@dataclass(frozen=True)
class ConsoleActivityPresentation:
    """Bounded, session-only presentation facts for one activity marker."""

    kind: ConsoleActivityKind
    label: str
    status: ConsoleActivityStatus
    call_id: str = ""
    arguments: str = ""
    result_preview: str | None = None
    started_at_monotonic: float | None = None
    elapsed_seconds: float | None = None
    approval_feedback: ApprovalFeedback | None = None

    def __post_init__(self) -> None:
        """Reject unbounded labels and values outside the public vocabulary."""
        if self.kind not in _CONSOLE_ACTIVITY_KINDS:
            raise ValueError("activity kind is invalid")
        if (
            not isinstance(self.label, str)
            or not self.label.strip()
            or len(self.label) > 200
            or "\n" in self.label
            or "\r" in self.label
        ):
            raise ValueError(
                "activity label must be a non-empty single line <= 200 chars"
            )
        if self.status not in CONSOLE_ACTIVITY_STATUSES:
            raise ValueError("activity status is invalid")
        if (
            len(self.call_id) > 512
            or len(self.arguments) > MAX_CONSOLE_TOOL_ARGUMENT_CHARS
        ):
            raise ValueError("tool activity fields exceed display bounds")


@dataclass(frozen=True, slots=True)
class ConsoleThinkingActivityRef:
    """Trusted UI identity and owner lookup for one supported thinking block."""

    activity_id: str
    assistant_message_id: str
    block_id: str
    label: str
    status: ConsoleActivityStatus


@dataclass(frozen=True, slots=True)
class RawCliPresentation:
    """Bounded, session-only display facts for one raw command invocation."""

    invocation_id: str
    caller: Literal["user", "model"]
    lifecycle_state: RawCliLifecycleState
    command: str
    shell: str
    cwd: str
    started_at_monotonic: float | None
    elapsed_seconds: float
    exit_code: int | None
    truncated: bool
    cleanup_proven: bool | None

    def __post_init__(self) -> None:
        """Reject values that are unbounded or outside the display contract."""
        if (
            type(self.invocation_id) is not str
            or not self.invocation_id.strip()
            or len(self.invocation_id) > 128
            or any(character in self.invocation_id for character in "\r\n\x00")
        ):
            raise ValueError(
                "invocation id must be nonblank single-line text <= 128 chars"
            )
        if self.lifecycle_state not in {
            "starting",
            "running",
            "stopping",
            "exited",
            "timed_out",
            "cancelled",
            "cleanup_unproven",
            "failed",
        }:
            raise ValueError("lifecycle state is invalid")
        if self.caller not in {"user", "model"}:
            raise ValueError("caller must be user or model")
        if type(self.command) is not str or not self.command.strip():
            raise ValueError("command must be nonblank text")
        try:
            command_bytes = len(self.command.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise ValueError("command must be valid UTF-8 text") from exc
        if "\x00" in self.command or command_bytes > 16 * 1024:
            raise ValueError("command must be NUL-free UTF-8 text <= 16 KiB")
        for field_name, value in (("shell", self.shell), ("cwd", self.cwd)):
            try:
                value_bytes = len(value.encode("utf-8")) if type(value) is str else 0
            except UnicodeEncodeError as exc:
                raise ValueError(f"{field_name} must be valid UTF-8 text") from exc
            if (
                type(value) is not str
                or not value.strip()
                or value_bytes > MAX_RAW_CLI_DISPLAY_FIELD_BYTES
                or any(character in value for character in "\r\n\x00")
            ):
                raise ValueError(
                    f"{field_name} must be nonblank single-line text <= "
                    f"{MAX_RAW_CLI_DISPLAY_FIELD_BYTES} bytes"
                )
        started_at = self.started_at_monotonic
        if self.lifecycle_state == "starting" and started_at is not None:
            raise ValueError("started at monotonic must be None before launch")
        if self.lifecycle_state == "running" and started_at is None:
            raise ValueError("started at monotonic is required after launch")
        if started_at is not None and (
            isinstance(started_at, bool)
            or not isinstance(started_at, (int, float))
            or not math.isfinite(started_at)
            or started_at < 0
        ):
            raise ValueError(
                "started at monotonic must be a finite nonnegative number or None"
            )
        for field_name, value in (("elapsed seconds", self.elapsed_seconds),):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{field_name} must be a finite nonnegative number")
        if self.exit_code is not None and type(self.exit_code) is not int:
            raise TypeError("exit code must be an integer or None")
        if type(self.truncated) is not bool:
            raise TypeError("truncated must be a boolean")
        if self.cleanup_proven is not None and type(self.cleanup_proven) is not bool:
            raise TypeError("cleanup proven must be a boolean or None")


CONSOLE_GLOBAL_WORKSPACE_ID = "global"
DEFAULT_CONSOLE_SESSION_TITLE = "Chat 1"

CONSOLE_AUTO_TITLE_MAX_LENGTH = 30
_DEFAULT_CONSOLE_SESSION_TITLE_RE = re.compile(r"^Chat \d+$")

# Parallel-agents spec S4 (task-5): user-adjustable global cap on
# simultaneous Console runs. Single source of truth for the default --
# ConsoleChatController.max_parallel_runs reads it as the get_cli_setting
# fallback, and settings_screen.py's DEFAULT_CONSOLE_MAX_PARALLEL_RUNS
# aliases it so the settings UI and the controller can never drift apart.
CONSOLE_DEFAULT_MAX_PARALLEL_RUNS = 3
# send_refusal_copy names at most this many busy sessions before folding
# the rest into an "and N more" suffix.
CONSOLE_CAP_REFUSAL_TITLE_LIMIT = 3


class ConsoleCitationPhase(str, Enum):
    """Approved structural phases for transient citation presentation."""

    CHECKING = "checking"
    REPAIRING = "repairing"
    SELECTED = "selected"


class ConsoleCitationNoticeCode(str, Enum):
    """Approved structural citation-result notices."""

    REPAIRED = "repaired"
    UNAVAILABLE = "unavailable"
    CANCELED = "canceled"


@dataclass(frozen=True)
class ConsoleCitationPresentation:
    """Content-free transient citation presentation metadata."""

    phase: ConsoleCitationPhase
    notice_code: ConsoleCitationNoticeCode | None = None
    original_attempt_available: bool = False

    def __post_init__(self) -> None:
        """Reject unbounded or non-structural presentation values."""
        if not isinstance(self.phase, ConsoleCitationPhase):
            raise ValueError("phase must be an approved ConsoleCitationPhase")
        if self.notice_code is not None and not isinstance(
            self.notice_code, ConsoleCitationNoticeCode
        ):
            raise ValueError(
                "notice_code must be an approved ConsoleCitationNoticeCode"
            )
        if type(self.original_attempt_available) is not bool:
            raise ValueError("original_attempt_available must be a bool")


def is_default_console_session_title(title: str) -> bool:
    """Return whether a session title is an auto-numbered default like ``Chat 3``."""
    return bool(_DEFAULT_CONSOLE_SESSION_TITLE_RE.match(str(title or "").strip()))


def derive_console_session_title(
    draft: str,
    *,
    max_length: int = CONSOLE_AUTO_TITLE_MAX_LENGTH,
) -> str:
    """Derive a conversation title from the first user message.

    Args:
        draft: Validated composer draft text.
        max_length: Maximum title length including the ellipsis suffix.

    Returns:
        A collapsed, truncated title, or an empty string for blank drafts.
    """
    collapsed = " ".join(str(draft or "").split())
    if not collapsed:
        return ""
    if len(collapsed) <= max_length:
        return collapsed
    if max_length < 3:
        return collapsed[:max_length]
    return f"{collapsed[: max_length - 3].rstrip()}..."


@dataclass(frozen=True)
class ConsoleStagedSource:
    """A source currently staged for use by Console."""

    source_id: str
    label: str
    source_type: str
    workspace_id: str | None = None


@dataclass(frozen=True)
class ConsoleWorkspaceContext:
    """Workspace and source policy state used before sending to a provider."""

    active_workspace_id: str = CONSOLE_GLOBAL_WORKSPACE_ID
    staged_sources: tuple[ConsoleStagedSource, ...] = ()
    active_run_id: str | None = None
    handoff_id: str | None = None

    @property
    def blocked_sources(self) -> list[ConsoleStagedSource]:
        """Return staged sources that cannot be used in the active workspace."""
        return [
            source
            for source in self.staged_sources
            if source.workspace_id not in (None, self.active_workspace_id)
        ]

    @property
    def allowed_sources(self) -> list[ConsoleStagedSource]:
        """Return staged sources available to the active workspace."""
        blocked = {source.source_id for source in self.blocked_sources}
        return [
            source for source in self.staged_sources if source.source_id not in blocked
        ]

    @property
    def has_policy_blocks(self) -> bool:
        """Return whether any staged source is blocked by workspace policy."""
        return bool(self.blocked_sources)

    @property
    def recovery_copy(self) -> str:
        """Human-readable recovery text for workspace policy blocks."""
        labels = ", ".join(source.label for source in self.blocked_sources)
        return f"Workspace policy blocked sources outside {self.active_workspace_id}: {labels}"


@dataclass(frozen=True)
class ConsoleProviderSelection:
    """Effective provider/model/base URL selected for a Console send."""

    provider: str
    base_url: str | None = None
    #: Internal routed-run snapshot authority; ordinary sessions follow live
    #: registry edits. Never populated from model-provided spawn arguments.
    base_url_is_pinned: bool = field(default=False, kw_only=True)
    #: Internal routed-run execution snapshot; raw provider still owns credentials.
    execution_provider: str = field(default="", kw_only=True)
    #: False only for a live session policy that must never fall back to a
    #: configured endpoint (notably a failed endpoint-adoption rollback).
    configured_endpoint_fallback_allowed: bool = True
    #: Explicit lifetime of the effective endpoint. Ephemeral session targets
    #: may reach the live adapter but must be omitted by every durable sink.
    endpoint_provenance: ConsoleEndpointProvenance = (
        ConsoleEndpointProvenance.DURABLE_CONFIGURATION
    )
    explicit_model: str | None = None
    configured_model: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    min_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    reasoning_effort: str | None = None
    reasoning_summary: str | None = None
    verbosity: str | None = None
    thinking_effort: str | None = None
    thinking_budget_tokens: int | None = None
    streaming: bool = True
    #: Optional per-session system prompt to prepend to provider messages.
    #: Not used for readiness resolution; carried through so the controller
    #: can build provider messages from a single selection snapshot.
    system_prompt: str | None = None
    workspace_context: ConsoleWorkspaceContext = field(
        default_factory=ConsoleWorkspaceContext
    )


#: The run copy while an automatic Library search (or the Library's first-use
#: build ahead of it) holds a preparing send (TASK-33621.20). Lives beside the
#: run state so the run chip's projection can keep it without importing the
#: lazily loaded `console_library_search` (TASK-33620.15.41).
CONSOLE_LIBRARY_SEARCHING_COPY = "Searching Library…"


@dataclass(frozen=True)
class ConsoleRunState:
    """Visible run state surfaced in Console controls and inspector."""

    status: ConsoleRunStatus = ConsoleRunStatus.IDLE
    visible_copy: str = ""

    @classmethod
    def blocked(cls, visible_copy: str) -> "ConsoleRunState":
        """Build a blocked run state with visible recovery copy."""
        return cls(ConsoleRunStatus.BLOCKED, visible_copy)

    @classmethod
    def retrying(
        cls, visible_copy: str = "Retrying failed response"
    ) -> "ConsoleRunState":
        """Build a retrying run state."""
        return cls(ConsoleRunStatus.RETRYING, visible_copy)

    @property
    def is_send_allowed(self) -> bool:
        """Return whether Console can accept a new send from this state."""
        return self.status in {
            ConsoleRunStatus.IDLE,
            ConsoleRunStatus.BLOCKED,
            ConsoleRunStatus.COMPLETED,
            ConsoleRunStatus.FAILED,
            ConsoleRunStatus.STOPPED,
        }

    @property
    def is_stop_allowed(self) -> bool:
        """Return whether Console can stop an active stream from this state."""
        return self.status in {
            ConsoleRunStatus.STREAMING,
            ConsoleRunStatus.CHECKING_CITATIONS,
        }


class ConsoleSubmitBlocker(StrEnum):
    """Why an accepted Console submit ended BLOCKED (TASK-33621.23).

    Code-owned tokens for the log: ``submit_draft`` writes the value on its
    attention warning and on the ``controller_submit`` send-stage line, which
    once read only ``status=blocked`` whatever the cause.
    """

    #: The request's trace could not be saved; the transcript card offers
    #: Retry / Send without capture / Cancel.
    TRACE_PROVENANCE = "trace_provenance"
    #: Trace capture for the provider call could not start; same card.
    TRACE_CALL = "trace_call"
    #: A trace pause's retry could not prove what was delivered.
    DELIVERY_UNKNOWN = "delivery_unknown"
    #: Dispatch settlement refused the turn (for example a hook); the turn
    #: is kept for Retry or Discard.
    DISPATCH_SETTLEMENT = "dispatch_settlement"
    #: Settling the accepted turn failed; kept for Retry or Discard.
    SETTLEMENT_FAILED = "settlement_failed"
    #: Another owner took over the saved turn; kept for recovery.
    OWNER_CHANGED = "owner_changed"
    #: Discard's prerequisite pass stopped before the provider by design.
    PREREQUISITES_ONLY = "prerequisites_only"
    #: Project-instruction setup refused the turn: no project folder could be
    #: chosen (the picker was cancelled or unavailable) or instructions were
    #: turned off from the picker.
    PROJECT_SETUP = "project_setup"
    #: The user declined the "Send project instructions?" notice (Cancel,
    #: Disable, Escape or its timeout); the turn was not sent (TASK-33621.98).
    PROJECT_INSTRUCTIONS_DECLINED = "project_instructions_declined"
    #: Any other check that blocked the turn without naming its own code (a
    #: hook, the private scratch space, the context check); ``submit_draft``
    #: applies it so a blocked send never logs without one.
    TURN_REFUSED = "turn_refused"


@dataclass(frozen=True)
class MessageAttachment:
    """One attachment carried by a Console message (position 0 = legacy slot)."""

    data: bytes | None
    mime_type: str
    display_name: str
    position: int

    @property
    def is_image(self) -> bool:
        """Unnamed legacy MIME defaults to an image for provider compatibility."""
        from tldw_chatbook.Chat.attachment_metadata import is_raster_image

        return not self.mime_type or is_raster_image(self.mime_type)


@dataclass(frozen=True, slots=True)
class ConsoleNextSendHistoryProjection:
    """Text-only canonical history used to estimate the next Console send."""

    rows: tuple[tuple[str, str], ...] = ()
    historical_media_count: int = 0


@dataclass(frozen=True)
class GenerationVariantMeta:
    """Per-variant image-generation metadata (mirrors a ``message_generation_metadata`` row).

    Position is deliberately NOT stored on the instance -- callers track it
    externally via index alignment with the owning message's attachments:
    index i of ``ConsoleChatMessage.generation_metadata`` always describes
    ``attachments[i]`` (attachment position i). ``to_row``/``from_row``
    convert to/from the DB sidecar row shape, which DOES carry an explicit
    ``position`` column (``ChaChaNotes_DB.set_message_generation_metadata`` /
    ``get_generation_metadata_for_messages``).
    """

    prompt: str
    negative_prompt: str
    backend: str
    model: str | None
    seed: int | None
    style: str | None
    params: dict[str, Any]

    def to_row(self, position: int) -> dict[str, Any]:
        """Convert to a ``message_generation_metadata`` row dict for ``position``.

        Args:
            position: The attachment position this variant's metadata
                belongs to (not carried on the instance itself).

        Returns:
            A dict shaped for
            ``CharactersRAGDB.set_message_generation_metadata``/
            ``ChatPersistenceService.create_message(generation_metadata=...)``.
        """
        return {
            "position": position,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "backend": self.backend,
            "model": self.model,
            "seed": self.seed,
            "style": self.style,
            "params_json": json.dumps(self.params),
        }

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "GenerationVariantMeta":
        """Build from a DB sidecar row dict (``position``/``created_at`` ignored).

        Args:
            row: A row dict as returned by
                ``get_generation_metadata_for_messages`` (or an equivalent
                mapping built by a test fake).

        Returns:
            The decoded metadata. An unparseable ``params_json`` degrades to
            an empty ``params`` dict rather than raising.
        """
        raw_params = row.get("params_json") or "{}"
        try:
            params = (
                json.loads(raw_params)
                if isinstance(raw_params, str)
                else dict(raw_params)
            )
        except (TypeError, ValueError):
            params = {}
        return cls(
            prompt=row["prompt"],
            negative_prompt=row.get("negative_prompt", ""),
            backend=row["backend"],
            model=row.get("model"),
            seed=row.get("seed"),
            style=row.get("style"),
            params=params,
        )


#: Leads every escaped message-id token (see ``message_dom_token``).
MESSAGE_DOM_TOKEN_ESCAPE = "_x"
#: Characters a Textual identifier may hold after its first one
#: (``textual.css.tokenize.IDENTIFIER``). A token always follows a literal
#: prefix such as ``console-message-``, so a leading digit (a uuid) is fine.
_DOM_TOKEN_SAFE = re.compile(r"[A-Za-z0-9_-]+")
_DOM_TOKEN_HEX = re.compile(r"(?:[0-9a-f]{2})*")


def message_dom_token(message_id: str) -> str:
    """Return the token the transcript puts in widget ids for ``message_id``.

    Every Console widget id and ``#...`` selector derived from a message id
    goes through this one mapping (TASK-33620.1.18.1.5), and so does a session
    tab's session id, which is the conversation id for a reopened chat
    (TASK-51157). An id that is not a Textual identifier raised BadIdentifier
    while its row was built: the durable hook row's old live
    ``hook:<preparation id>``, and on reopen any thinking reply, whose
    stored (caller-supplied) id restore keeps as its Console id.

    An id made only of ``[A-Za-z0-9_-]`` that does not start with
    ``MESSAGE_DOM_TOKEN_ESCAPE`` is returned byte-identical, so every uuid,
    ``hook-<uuid>`` and ``raw-cli-run-<n>`` id, and every selector, test and
    style written against one, is unchanged. Any other id becomes the escape
    marker followed by the lowercase hex of its UTF-8 bytes. A valid id that
    starts with the marker is escaped too, so the unchanged ids and the
    escaped ids never overlap and two distinct ids never share a token
    (``hook:abc`` and ``hook-abc`` stay apart). The mapping never raises.

    Args:
        message_id: A Console message or session id, any string.

    Returns:
        A token that is a valid Textual identifier after any letter-led prefix.
    """
    if _DOM_TOKEN_SAFE.fullmatch(message_id) and not message_id.startswith(
        MESSAGE_DOM_TOKEN_ESCAPE
    ):
        return message_id
    return MESSAGE_DOM_TOKEN_ESCAPE + message_id.encode("utf-8", "surrogatepass").hex()


def message_id_from_dom_token(token: str) -> str:
    """Invert ``message_dom_token``, for code that reads an id out of a widget id.

    Args:
        token: The part of a widget id after its literal prefix.

    Returns:
        The message id that ``message_dom_token`` mapped to ``token``. Any
        other token, including a marker-led one the mapping never mints (such
        as ``_x41``, whose decoded ``A`` would not have been escaped), is
        returned unchanged.
    """
    if not token.startswith(MESSAGE_DOM_TOKEN_ESCAPE):
        return token
    body = token[len(MESSAGE_DOM_TOKEN_ESCAPE) :]
    if not _DOM_TOKEN_HEX.fullmatch(body):
        return token
    try:
        decoded = bytes.fromhex(body).decode("utf-8", "surrogatepass")
    except UnicodeDecodeError:
        return token
    return decoded if message_dom_token(decoded) == token else token


@dataclass
class ConsoleChatMessage:
    """A native Console transcript message."""

    role: ConsoleMessageRole
    content: str
    id: str = field(default_factory=lambda: str(uuid4()))
    turn_id: str | None = None
    trace_turn_id: str | None = None
    status: ConsoleMessageStatus = "complete"
    persisted_message_id: str | None = None
    #: Set on a question when its send starts. It counts until the question is
    #: refused or saved (see ``is_pending_echo``). Session-only, never persisted.
    awaits_acceptance: bool = False
    #: Persisted id of this node's PARENT in the conversation tree (None for a
    #: root / not-yet-known parent). Distinct from ``persisted_message_id``
    #: (this node's own persisted id). Used to reconstruct the active path.
    parent_message_id: str | None = None
    #: Transient (non-persisted) sibling-navigation hints the store fills in on
    #: active-path snapshots so the renderer can show `<`/`>` + an `n/m` counter
    #: without reaching into store internals. Default 0/1 = "no siblings".
    sibling_index: int = 0
    sibling_count: int = 1
    variants: "ConsoleVariantSet | None" = None
    feedback: ConsoleMessageFeedback | None = None
    image_data: bytes | None = None
    image_mime_type: str | None = None
    attachment_label: str | None = None
    attachments: tuple["MessageAttachment", ...] = ()
    #: Per-variant image-generation metadata, index-aligned with
    #: ``attachments`` (index i describes attachment position i). An empty
    #: tuple (the default) means this is NOT a generation message.
    generation_metadata: tuple["GenerationVariantMeta", ...] = ()
    #: Captured provider exchanges for this turn (Conversation Inspector).
    #: Tuple for snapshot-safety; the store replaces, never mutates.
    exchanges: tuple["ExchangeCapture", ...] = ()
    #: Safe current-session citation UI state. Never persisted or restored.
    citation_presentation: ConsoleCitationPresentation | None = None
    #: TASK-33620.7: accepted captured source count attached to this turn.
    #: Session-only like ``citation_presentation``; never persisted.
    evidence_source_count: int | None = None
    #: Structured activity-header facts. Session-only; never persisted,
    #: restored, sent to a provider, or written to the agent run log.
    activity_presentation: ConsoleActivityPresentation | None = None
    #: Explicit primary model-round ownership for one TOOL activity marker.
    #: None means the marker is not owned by a model round (for example a
    #: trailing change summary), never "infer from its sequence position".
    activity_round_ordinal: int | None = None
    #: Raw command lifecycle and authority display facts. Session-only and
    #: callback-free; never persisted, restored, or projected to a provider.
    raw_cli_presentation: RawCliPresentation | None = None
    #: TASK-1860: the FULL, untruncated tool result behind a TOOL marker.
    #: ``content`` is a preview capped by the Console display setting, so
    #: without this the whole result was unreachable from the transcript --
    #: the user could not tell a complete result from its first N characters,
    #: and a failed call showed only its failure line. None for every message
    #: that is not a tool marker, and for a marker whose result was short
    #: enough that ``content`` already shows all of it.
    tool_output_full: str | None = None
    #: TASK-1366: the raw (file_path, before, after) contents behind a
    #: file-writing TOOL marker, captured live at the provider's strip seam
    #: (``BuiltinToolProvider.invoke``) for the transcript's inline diff
    #: row. Session-only display state: TOOL markers return from
    #: ``append_message`` before the persistence path, so this is NEVER
    #: persisted, and it is never echoed to the model or the run log --
    #: ``content``/``tool_output_full`` (post-strip text) are the only
    #: forms those consumers see. None for non-diff rows and for
    #: resume-rebuilt markers (AgentRunsDB holds only the stripped record,
    #: so a resumed run renders exactly as pre-diff).
    tool_diff: tuple[str, str, str] | None = None
    #: TASK-1972: set on a change-summary transcript row -- the agent run
    #: whose diff the row reviews. Session-only, never persisted; resume
    #: re-derives it from change_snapshots. The `v` action needs to know
    #: WHICH turn it opens, not guess from row position.
    change_review_run_id: str | None = None
    # Normalized token usage for THIS generation (None for user rows, legacy
    # rows, and providers that reported nothing). Persisted as usage_json.
    usage: "ProviderUsage | None" = None
    # TASK-2364: structured facts ABOUT the turn -- engine provenance, the
    # interrupted flag, and a voice row's transcript status. None for rows
    # that predate the field and for every turn with nothing to record.
    # Persisted as the local-only metadata_json column; the point of the
    # field is that machine consumers (reseed, exports, summaries) read it
    # instead of string-matching UI copy in ``content``.
    metadata: "MessageMetadata | None" = None
    # Provider-approved model thinking owned by this exact assistant generation.
    # Both supported text and unsupported raw JSON are repr-hidden so routine
    # diagnostics cannot disclose them.
    thinking: "ThinkingEnvelope | None" = field(default=None, repr=False)
    opaque_thinking_json: str | None = field(default=None, repr=False)
    thinking_warning: str | None = None
    thinking_actions_enabled: bool = True
    # Private provider state owned by this exact assistant generation. It is
    # deliberately excluded from repr/render content while remaining part of
    # ordinary dataclass equality/copy semantics.
    provider_continuation: "ProviderContinuationCheckpoint | None" = field(
        default=None,
        repr=False,
    )
    # Safe restore/display facts kept separate from the private checkpoint.
    provider_continuation_warning: str | None = None
    provider_continuation_remote: bool = False
    provider_continuation_message_version: int | None = None
    # Portable closed lifecycle state.  Continuation actions stay separately
    # gated until a restored owner has a committed, freshly rebound version.
    assistant_generation_state: str | None = None
    #: The text the saved row still holds while a new attempt replaces it, see
    #: ``remember_replaced_text``. Session-only, never persisted.
    replaced_text: tuple[Any, ...] | None = field(
        default=None, repr=False, compare=False
    )
    # TASK-33621.195 AC#6: an empty reply row that reopened as the
    # checkpoint-free owner reads its card's first sentence, not the state copy.
    dispatch_row_copy: str | None = None
    provider_continuation_actions_enabled: bool = True
    # A durable generation advanced, but this process could not read a
    # canonical projection at or beyond the proven version.  Quarantined rows
    # are never rendered or sent with their stale body; the store exposes a
    # placeholder until an explicit canonical reload succeeds.
    generation_projection_quarantined: bool = False
    generation_projection_quarantine_version: int | None = None
    generation_projection_quarantine_reason: str | None = None
    # task-3401.4: structured facts about a generated VIDEO (slug name,
    # prompt/backend/seed/shape) -- the tombstone card's payload after the
    # ephemeral bytes are gone (ADR-044). Persisted as a namespaced key in
    # the same local-only metadata_json column. Mutually exclusive with
    # ``metadata`` by construction (a video row never carries turn
    # provenance and vice versa; persistence prefers this when set so a
    # resume+edit can never clobber the video payload). None for every
    # non-video message.
    video_metadata: "VideoGenerationMetadata | None" = None
    #: Render-only live activity line for an IN-FLIGHT assistant row ("⚙
    #: read_file · 4s"). Set by nothing that owns messages: the store never
    #: writes it, no persistence path reads it, and it is never echoed to a
    #: model or a run log. ``ConsoleTranscript`` alone stamps it, on a
    #: throwaway ``replace()`` copy made inside its row-planning walk (the
    #: same seam ``tool_output_full`` expansion uses), from a value the
    #: 0.2s Console poll re-derives every tick. It is therefore always
    #: ``""`` on every message the rest of the app ever sees.
    live_activity: str = ""
    #: task-31386: render-only companion to ``live_activity`` -- the Textual
    #: action a click on the row's "abandon call" affordance runs, set only
    #: while the primary's tool call has run long enough to offer it. Same
    #: ownership and lifetime rules as ``live_activity``.
    live_activity_action: str = ""
    # Derived only from verified operational receipts; never Retry authority.
    mixin_usage_count: int | None = field(default=None, repr=False)
    mixin_replay_status: Literal["legacy", "recorded", "unavailable"] | None = field(
        default=None, repr=False
    )
    #: True while this row holds what a fork copied from its source chat, and
    #: not an answer generated in the fork. Session-only; never persisted.
    fork_copy: bool = False

    def remember_replaced_text(self) -> None:
        """Keep what the saved row holds before a Retry clears it here.

        A Stop that could not be saved compares the row to it later, to tell
        another writer's text from the old attempt's (TASK-57812). Regenerate and
        Continue need no copy: their refused Stop has a recovery card.
        """
        self.replaced_text = (self.content, self.thinking, self.opaque_thinking_json)

    @property
    def provider_images(self) -> tuple[MessageAttachment, ...]:
        """Return image-bearing slots in their original position order."""
        return tuple(a for a in self.attachments if a.data is not None and a.is_image)


#: Field names per message class, for ``copy_console_message``.
_MESSAGE_FIELD_NAMES: dict[type, KeysView[str]] = {}


def copy_console_message(message: ConsoleChatMessage) -> ConsoleChatMessage:
    """Return what ``dataclasses.replace(message)`` returns, without ``__init__``.

    ``replace`` rebuilds the message through its generated ``__init__``: about
    16 us for this ~50-field class. The store snapshots every active-path
    message several times per post-action Console sync, so at 3,000 messages
    that alone held the event loop for ~0.24 s per sync (TASK-33628.5.2).
    For a class whose fields are all ``init`` fields and that has no
    ``__post_init__`` -- ``ConsoleChatMessage``, pinned by
    ``Tests/Chat/test_console_message_copy.py`` -- ``replace`` amounts to a
    new instance holding the same field values and nothing else, which is
    what this builds directly. Any other class goes through ``replace``.

    Args:
        message: The message to copy.

    Returns:
        A shallow copy that shares field values with ``message``.
    """
    cls = type(message)
    names = _MESSAGE_FIELD_NAMES.get(cls)
    if names is None:
        if hasattr(cls, "__post_init__") or not all(f.init for f in fields(cls)):
            return replace(message)
        names = _MESSAGE_FIELD_NAMES[cls] = dict.fromkeys(
            f.name for f in fields(cls)
        ).keys()
    values = message.__dict__
    copied = object.__new__(cls)
    if cls is ConsoleChatMessage and values.keys() == names:
        copied.__dict__ = values.copy()
    else:
        copied.__dict__.update({name: values[name] for name in names})
    return copied

@dataclass(frozen=True)
class ConsoleVariant:
    """One regenerated variant for a turn."""

    content: str
    thinking: "ThinkingEnvelope | None" = field(default=None, repr=False)
    opaque_thinking_json: str | None = field(default=None, repr=False)
    thinking_warning: str | None = None
    thinking_actions_enabled: bool = True
    usage: "ProviderUsage | None" = None
    metadata: "MessageMetadata | None" = None
    provider_continuation: "ProviderContinuationCheckpoint | None" = field(
        default=None, repr=False
    )
    provider_continuation_warning: str | None = None
    provider_continuation_remote: bool = False
    provider_continuation_actions_enabled: bool = True
    assistant_generation_state: str | None = None
    id: str = field(default_factory=lambda: str(uuid4()))
    mixin_usage_count: int | None = field(default=None, repr=False)
    mixin_replay_status: Literal["legacy", "recorded", "unavailable"] | None = field(
        default=None, repr=False
    )


@dataclass
class ConsoleVariantSet:
    """Regenerated variants for one turn with current selection state."""

    turn_id: str
    variants: list[ConsoleVariant]
    selected_index: int = 0

    @classmethod
    def from_contents(
        cls,
        *,
        turn_id: str,
        contents: list[str],
        selected_index: int = 0,
    ) -> "ConsoleVariantSet":
        """Build a variant set from raw message contents."""
        if not contents:
            raise ValueError("ConsoleVariantSet requires at least one variant")
        if selected_index < 0 or selected_index >= len(contents):
            raise ValueError("selected_index must reference an existing variant")
        return cls(
            turn_id=turn_id,
            variants=[ConsoleVariant(content) for content in contents],
            selected_index=selected_index,
        )

    @classmethod
    def from_generations(
        cls,
        *,
        turn_id: str,
        generations: list[ConsoleVariant],
        selected_index: int = 0,
    ) -> "ConsoleVariantSet":
        """Build a variant set from complete generation-owned values."""
        if not generations:
            raise ValueError("ConsoleVariantSet requires at least one variant")
        if selected_index < 0 or selected_index >= len(generations):
            raise ValueError("selected_index must reference an existing variant")
        return cls(
            turn_id=turn_id,
            variants=list(generations),
            selected_index=selected_index,
        )

    @property
    def current(self) -> ConsoleVariant:
        """Return the currently selected variant."""
        return self.variants[self.selected_index]

    @property
    def can_go_previous(self) -> bool:
        """Return whether a previous variant exists."""
        return self.selected_index > 0

    @property
    def can_go_next(self) -> bool:
        """Return whether a next variant exists."""
        return self.selected_index < len(self.variants) - 1


@dataclass(frozen=True)
class ProjectInstructionPreview:
    """Disposable, user-requested preview of automatic project context.

    Only ``next_send_payload`` may contain the instruction body. The remaining
    fields are content-free metadata suitable for the Context diagnostics UI.
    """

    relative_source: str | None
    scope: str
    byte_count: int
    outcomes: tuple[str, ...]
    warning_codes: tuple[str, ...]
    next_send_payload: dict[str, Any]


@dataclass(frozen=True)
class ProjectInstructionActivationEvent:
    """Content-free notice that project guidance changed for one run."""

    relative_sources: tuple[str, ...] = ()
    scopes: tuple[str, ...] = ()
    outcome_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        fields = (
            self.relative_sources,
            self.scopes,
            self.outcome_codes,
        )
        if any(
            not isinstance(value, str) or "\n" in value or "\r" in value
            for values in fields
            for value in values
        ):
            raise ValueError(
                "project instruction event values must be single-line text"
            )


def _empty_profile_context_snapshot() -> "ProfileContextSnapshot":
    """Avoid loading encrypted profile storage from this pure models module."""

    from tldw_chatbook.Personal_Context.context_service import ProfileContextSnapshot

    return ProfileContextSnapshot.empty()


@dataclass(frozen=True)
class ConsoleContextSnapshot:
    """Independent snapshot of current transcript and next-send provider payload.

    ``frozen=True`` prevents reassigning the snapshot's top-level fields.
    ``independent`` means the snapshot is safe from store mutation: the
    ``current_messages`` and ``next_send_payload`` structures are copied at
    creation time, so mutating them does not change the underlying store.
    It does *not* promise deep immutability of nested values.
    """

    current_messages: list[ConsoleChatMessage]
    next_send_payload: dict[str, Any]
    project_instruction_preview: ProjectInstructionPreview | None = None
    personal_context_snapshot: "ProfileContextSnapshot" = field(
        default_factory=lambda: _empty_profile_context_snapshot()
    )


def fold_greeting_into_system_prompt(system_prompt: str, greeting: str) -> str:
    """Return the system content carrying a seeded assistant greeting.

    Strict providers (Anthropic, Gemini) reject an assistant-first message
    array, so a seeded character greeting cannot ride in the message list
    (task-427) -- but dropping it entirely makes the model contradict the
    greeting the user already read in the transcript (task-1531). Folding
    the greeting into the system row delivers it to every provider while
    keeping the message array user-first. The configured system prompt is
    kept verbatim at the start; the greeting block is appended after it.

    Args:
        system_prompt: The session's configured system prompt ("" for none).
        greeting: The seeded assistant greeting text ("" for none).

    Returns:
        The combined system content; "" when both inputs are blank.
    """
    greeting_text = (greeting or "").strip()
    if not greeting_text:
        return system_prompt
    opener_block = (
        "You already opened this conversation with the following message, "
        f"which the user has seen:\n{greeting_text}"
    )
    if not (system_prompt or "").strip():
        return opener_block
    return f"{system_prompt}\n\n{opener_block}"


# Definition-time inputs for optional in-memory pending display.
_CONSOLE_PENDING_COPY_SOURCE = (
    console_pending_round_copy_for,
    console_pending_round_copy_for.__code__,
    console_pending_round_copy_for.__globals__,
    console_pending_round_copy_for.__defaults__,
    console_pending_round_copy_for.__kwdefaults__,
    tuple((console_pending_round_copy_for.__kwdefaults__ or {}).items()),
    console_pending_round_copy_for.__closure__,
    tuple(
        (cell, cell.cell_contents)
        for cell in console_pending_round_copy_for.__closure__ or ()
    ),
)


_CONSOLE_PENDING_COPY_KIND_SOURCE = (
    console_pending_round_copy,
    console_pending_round_copy.__code__,
    console_pending_round_copy.__globals__,
    console_pending_round_copy.__defaults__,
    console_pending_round_copy.__kwdefaults__,
    tuple((console_pending_round_copy.__kwdefaults__ or {}).items()),
    console_pending_round_copy.__closure__,
    tuple(
        (cell, cell.cell_contents)
        for cell in console_pending_round_copy.__closure__ or ()
    ),
)


CONSOLE_FORK_TITLE_MAX_LENGTH = 60


def validate_console_fork_title(value: object) -> str:
    """Return one normalized, bounded Console fork title.

    Args:
        value: Raw value received from the Console naming dialog.

    Returns:
        A nonblank title normalized by the shared Console title helper.

    Raises:
        ValueError: If ``value`` is not text or normalizes to blank.
    """

    if type(value) is not str:
        raise ValueError("Fork title must be text.")
    normalized = derive_console_session_title(
        value,
        max_length=CONSOLE_FORK_TITLE_MAX_LENGTH,
    )
    if not normalized:
        raise ValueError("Fork title cannot be blank.")
    return normalized


class ConsoleForkTitleInput(BaseModel):
    """Strict shared validation boundary for the Console fork naming dialog."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    title: str = Field(min_length=1, max_length=CONSOLE_FORK_TITLE_MAX_LENGTH)

    @field_validator("title", mode="before")
    @classmethod
    def _normalize_title(cls, value: object) -> str:
        return validate_console_fork_title(value)


@dataclass(frozen=True)
class ConsoleViewHookSlot:
    """One runtime-object attribute a mounted Console view owns.

    Args:
        name: The attribute name on the target object.
        target: Which runtime object holds it — ``"controller"``,
            ``"store"`` or ``"wake"`` (the controller's
            ``fleet_wake`` coordinator).
        viewless_default: What `detach_view` restores. Almost always
            `None`, which is every one of these slots' documented
            "no UI wired" value.
    """

    name: str
    target: str
    viewless_default: Any = None
    #: WHY this slot's viewless default is correct — i.e. what the
    #: production read site does with it. Task 4's rule: a `None` default
    #: is only allowed where the read site's own guard makes `None` mean
    #: the semantically right thing (inert, or fail-closed); anywhere the
    #: guard's fallback is a WRONG answer, the default must be an explicit
    #: callable. Kept next to the value so the two cannot drift.
    why: str = ""


# -- Per-session narrow-only Console tool override contracts and codec ------

TOOL_OVERRIDES_SCHEMA_VERSION = 1
MAX_DISABLED_TOOLS = 512
MAX_TOOL_ID_LENGTH = 256
NON_TOGGLEABLE_TOOL_IDS: frozenset[str] = frozenset(
    {"runtime:find_tools", "runtime:load_tools"}
)

_ALLOWED_NON_MCP_SOURCES: frozenset[str] = frozenset(
    {
        "builtin",
        "local",
        "raw_shell",
        "virtual_cli",
        "calendar",
        "canvas",
        "library",
        "library_rag",
        "personal-context",
        "plugin_mcp",
        "profile",
        "code_review",
        "archive_recovery",
        "skill",
        "runtime",
    }
)
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._/@:-]+$")


class ToolOverrideReadStatus(Enum):
    """Hydration and integrity state of a session's stored tool overrides."""

    ABSENT = "absent"
    VALID = "valid"
    UNHYDRATED = "unhydrated"
    CORRUPT = "corrupt"


class ToolOverrideConflictError(RuntimeError):
    """Raised when a CAS write sees a stale revision or invalid override state."""


@dataclass(frozen=True, slots=True)
class ConsoleSessionToolOverrides:
    """Immutable per-session narrow-only tool disable overrides."""

    disabled_tools: frozenset[str] = frozenset()
    revision: int = 0
    read_status: ToolOverrideReadStatus = ToolOverrideReadStatus.ABSENT
    error_detail: str | None = None

    @property
    def blocks_send(self) -> bool:
        """True when persistence state must fail closed before Send."""
        return self.read_status in {
            ToolOverrideReadStatus.UNHYDRATED,
            ToolOverrideReadStatus.CORRUPT,
        }


def mcp_canonical_tool_id(server_key: str, raw_tool_name: str) -> str:
    """Build the canonical override key for an MCP hub tool.

    Args:
        server_key: Canonical MCP server identifier (e.g. ``builtin:tldw_chatbook``).
        raw_tool_name: Tool name exposed by that server.

    Returns:
        Canonical override key formatted as ``mcp:<server_key>::<raw_tool_name>``.
    """
    return f"mcp:{server_key}::{raw_tool_name}"


def is_valid_canonical_tool_id(tool_id: str) -> bool:
    """Return True when ``tool_id`` is a valid toggleable canonical tool key.

    Args:
        tool_id: Candidate canonical tool key.

    Returns:
        True if ``tool_id`` is well-formed and toggleable; False otherwise.
    """
    if not isinstance(tool_id, str) or not tool_id or len(tool_id) > MAX_TOOL_ID_LENGTH:
        return False
    if tool_id in NON_TOGGLEABLE_TOOL_IDS:
        return False
    if any(ch.isspace() or ord(ch) < 32 for ch in tool_id):
        return False
    if tool_id.startswith("mcp:"):
        body = tool_id[4:]
        if "::" not in body:
            return False
        server_key, raw_name = body.split("::", 1)
        return bool(
            server_key
            and raw_name
            and "::" not in raw_name
            and _SEGMENT_RE.match(server_key)
            and _SEGMENT_RE.match(raw_name)
        )
    if "::" in tool_id or ":" not in tool_id:
        return False
    source, name = tool_id.split(":", 1)
    return bool(
        source in _ALLOWED_NON_MCP_SOURCES
        and name
        and ":" not in name
        and _SEGMENT_RE.match(name)
    )


def split_disabled_tool_ids(
    disabled_tools: Collection[str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Partition valid disabled keys into ``(all_ids, mcp_hub_tool_ids, runtime_names)``.

    Args:
        disabled_tools: Collection of candidate canonical tool keys.

    Returns:
        Tuple of ``(all_valid_ids, mcp_hub_tool_ids, runtime_tool_names)``.
    """
    valid = frozenset(k for k in disabled_tools if is_valid_canonical_tool_id(k))
    mcp_hub_ids = frozenset(k[4:] for k in valid if k.startswith("mcp:"))
    runtime_names = frozenset(k[8:] for k in valid if k.startswith("runtime:"))
    return valid, mcp_hub_ids, runtime_names


def encode_tool_overrides(overrides: ConsoleSessionToolOverrides) -> str:
    """Serialize validated overrides to deterministic JSON.

    Args:
        overrides: Override snapshot to serialize.

    Returns:
        Compact deterministic ASCII JSON string.

    Raises:
        ValueError: If overrides are unhydrated/corrupt, exceed the entry cap,
            or contain any invalid or non-toggleable tool ID.
    """
    if overrides.read_status in {
        ToolOverrideReadStatus.UNHYDRATED,
        ToolOverrideReadStatus.CORRUPT,
    }:
        raise ValueError("Cannot serialize unhydrated or corrupt tool overrides")
    disabled = sorted(overrides.disabled_tools)
    if len(disabled) > MAX_DISABLED_TOOLS:
        raise ValueError(f"Too many disabled tools (max {MAX_DISABLED_TOOLS})")
    for item in disabled:
        if not is_valid_canonical_tool_id(item):
            raise ValueError(f"Invalid canonical tool id: {item!r}")
    return json.dumps(
        {"v": TOOL_OVERRIDES_SCHEMA_VERSION, "disabled": disabled},
        separators=(",", ":"),
        ensure_ascii=True,
    )


def decode_tool_overrides(
    raw_json: str | None, *, revision: int = 0
) -> ConsoleSessionToolOverrides:
    """Strictly parse stored override JSON; malformed payloads fail closed as CORRUPT.

    Args:
        raw_json: Raw JSON string from persistence, or ``None`` if absent.
        revision: Storage CAS revision associated with the loaded payload.

    Returns:
        Parsed :class:`ConsoleSessionToolOverrides`. Never raises on corrupt input;
        returns ``CORRUPT`` with empty ``disabled_tools`` and ``error_detail`` instead.
    """
    if raw_json is None:
        return ConsoleSessionToolOverrides(
            disabled_tools=frozenset(),
            revision=revision,
            read_status=ToolOverrideReadStatus.ABSENT,
        )
    if not isinstance(raw_json, str):
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Stored tool overrides must be a JSON string.",
        )
    try:
        payload = strict_json_loads(raw_json)
    except (StrictJSONError, ValueError, TypeError) as exc:
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail=f"Invalid tool overrides JSON: {exc}",
        )
    if not isinstance(payload, dict) or set(payload.keys()) != {"v", "disabled"}:
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Unexpected tool overrides JSON structure.",
        )
    version = payload.get("v")
    if type(version) is not int or version != TOOL_OVERRIDES_SCHEMA_VERSION:
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Unsupported tool overrides schema version.",
        )
    disabled_raw = payload.get("disabled")
    if not isinstance(disabled_raw, list) or len(disabled_raw) > MAX_DISABLED_TOOLS:
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Invalid disabled tool list.",
        )
    seen: set[str] = set()
    for entry in disabled_raw:
        if not is_valid_canonical_tool_id(entry) or entry in seen:
            return ConsoleSessionToolOverrides(
                revision=revision,
                read_status=ToolOverrideReadStatus.CORRUPT,
                error_detail=f"Invalid or duplicate tool override entry: {entry!r}",
            )
        seen.add(entry)
    return ConsoleSessionToolOverrides(
        disabled_tools=frozenset(seen),
        revision=revision,
        read_status=ToolOverrideReadStatus.VALID,
    )
