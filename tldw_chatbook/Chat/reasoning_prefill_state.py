"""Bounded process-memory ownership of authored native reasoning for one chat.

Calls are synchronous on the owning Console thread. Slot edits, accepted turns,
and provider attempts have independent identities. This object has no persistence
or provider behavior; only explicit editor accessors expose authored values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from tldw_chatbook.Chat.console_prompt_queue import MAX_CONSOLE_QUEUE_ENTRIES
from tldw_chatbook.Chat.reasoning_prefill import (
    PrefillSnapshot,
    PrefillValidationError,
    PrefillValue,
    make_prefill_value,
)

MAX_PREFILL_RESERVATIONS = MAX_CONSOLE_QUEUE_ENTRIES + 1


class PrefillReservationLimitError(ValueError):
    """New ownership cannot evict unresolved accepted submissions."""


@dataclass
class _Reservation:
    snapshot: PrefillSnapshot | None = field(repr=False)
    phase: Literal["reserved", "running", "failed", "unknown"] = "reserved"
    attempt_id: str | None = None
    assistant_message_id: str | None = None
    attempted_ids: set[str] = field(default_factory=set, repr=False)


class ReasoningPrefillState:
    """Own two editor slots and at most one primary plus the queued submissions."""

    def __init__(self) -> None:
        self._next_value: PrefillValue | None = None
        self._pinned_value: PrefillValue | None = None
        self._next_revision = 0
        self._pinned_revision = 0
        self._editor_revision = 0
        self._reservations: dict[str, _Reservation] = {}
        # Body-free tombstones last for the chat's live session: an old accepted
        # ID must never resurrect just because its captured body was released.
        self._retired: set[str] = set()

    @property
    def next_value(self) -> PrefillValue | None:
        """Return the literal next-send editor value, including disabled text."""
        return self._next_value

    @property
    def pinned_value(self) -> PrefillValue | None:
        """Return the literal pinned editor value, including disabled text."""
        return self._pinned_value

    @property
    def next_revision(self) -> int:
        """Return the current next-send edit revision."""
        return self._next_revision

    @property
    def pinned_revision(self) -> int:
        """Return the current pin edit revision."""
        return self._pinned_revision

    @property
    def editor_revision(self) -> int:
        """Combined editor baseline, including consumption without slot edits."""
        return self._editor_revision

    @staticmethod
    def _checked_value(value: PrefillValue | None) -> PrefillValue | None:
        if value is None:
            return None
        if not isinstance(value, PrefillValue):
            raise PrefillValidationError("Reasoning prefill is invalid.")
        return make_prefill_value(value.text, value.enabled)

    def set_next(self, value: PrefillValue | None) -> int:
        """Apply an explicit next-send edit and advance even identical writes."""
        checked = self._checked_value(value)
        self._next_value = checked
        self._next_revision += 1
        self._editor_revision += 1
        return self._next_revision

    def set_pinned(self, value: PrefillValue | None) -> int:
        """Apply an explicit pin edit without changing accepted snapshots."""
        checked = self._checked_value(value)
        self._pinned_value = checked
        self._pinned_revision += 1
        self._editor_revision += 1
        return self._pinned_revision

    def _next_is_leased(self) -> bool:
        return any(
            entry.snapshot is not None
            and entry.snapshot.source == "next_send"
            and entry.snapshot.revision == self._next_revision
            for entry in self._reservations.values()
        )

    def reserve(
        self, submission_id: str, *, use_next: bool = True
    ) -> PrefillSnapshot | None:
        """Freeze a submission's seed or absence, leasing next-send only once.

        Raises:
            PrefillReservationLimitError: The bounded owner set is already full.
            PrefillValidationError: The caller supplied an invalid identity.
        """
        if (
            type(submission_id) is not str
            or not submission_id
            or type(use_next) is not bool
        ):
            raise PrefillValidationError("Reasoning prefill reservation is invalid.")
        if submission_id in self._retired:
            return None
        if submission_id in self._reservations:
            return self._reservations[submission_id].snapshot
        if len(self._reservations) >= MAX_PREFILL_RESERVATIONS:
            raise PrefillReservationLimitError(
                "Reasoning prefill reservations are full."
            )
        selected = self._selected_value(use_next=use_next)
        snapshot = PrefillSnapshot(submission_id, *selected) if selected else None
        self._reservations[submission_id] = _Reservation(snapshot)
        return snapshot

    def _selected_value(self, *, use_next: bool):
        if (
            use_next
            and self._next_value
            and self._next_value.enabled
            and not self._next_is_leased()
        ):
            return self._next_value, "next_send", self._next_revision
        if self._pinned_value and self._pinned_value.enabled:
            return self._pinned_value, "pinned", self._pinned_revision
        return None

    def preview_snapshot(self, *, use_next: bool = True) -> PrefillSnapshot | None:
        """Return a non-custodial preview without changing editor or turn state."""
        if type(use_next) is not bool:
            raise PrefillValidationError("Reasoning prefill preview is invalid.")
        selected = self._selected_value(use_next=use_next)
        return (
            PrefillSnapshot("preview:reasoning-prefill", *selected)
            if selected
            else None
        )

    def snapshot(self, submission_id: str) -> PrefillSnapshot | None:
        """Read the exact accepted body, never today's editor state."""
        entry = self._reservations.get(submission_id)
        return entry.snapshot if entry else None

    def begin_attempt(
        self,
        submission_id: str,
        attempt_id: str,
        *,
        assistant_message_id: str | None = None,
    ) -> bool:
        """Admit the first attempt or an explicit fresh retry from failed state."""
        entry = self._reservations.get(submission_id)
        if (
            entry is None
            or entry.phase not in ("reserved", "failed")
            or type(attempt_id) is not str
            or not attempt_id
            or attempt_id in entry.attempted_ids
        ):
            return False
        entry.attempted_ids.add(attempt_id)
        entry.attempt_id = attempt_id
        entry.assistant_message_id = assistant_message_id
        entry.phase = "running"
        return True

    def running_with_seed(self, assistant_message_id: str) -> bool:
        """Whether this exact reply is currently generating with a seed."""
        return any(
            entry.assistant_message_id == assistant_message_id
            and entry.phase == "running"
            and entry.snapshot is not None
            for entry in self._reservations.values()
        )

    def _retire(self, submission_id: str, *, consume: bool) -> None:
        entry = self._reservations.pop(submission_id)
        snapshot = entry.snapshot
        if (
            consume
            and snapshot
            and snapshot.source == "next_send"
            and snapshot.revision == self._next_revision
        ):
            self._next_value = None
            self._editor_revision += 1
        self._retired.add(submission_id)

    def settle(
        self,
        submission_id: str,
        *,
        attempt_id: str | None,
        outcome: Literal["complete", "stopped", "failed", "unknown", "released"],
        dispatched: bool,
    ) -> bool:
        """Settle only the owning attempt; stale and repeated callbacks are no-ops.

        Completion and dispatched stop consume only the captured next revision.
        Failure retains ownership for explicit retry; unknown delivery admits
        only the separate explicit discard operation. Release cannot end a live
        attempt. Before dispatch, cancellation uses ``stopped, dispatched=False``.
        """
        entry = self._reservations.get(submission_id)
        if (
            entry is None
            or type(dispatched) is not bool
            or outcome not in ("complete", "stopped", "failed", "unknown", "released")
        ):
            return False
        if attempt_id is None:
            if (
                entry.phase != "reserved"
                or entry.attempt_id is not None
                or dispatched
                or outcome not in ("released", "stopped")
            ):
                return False
            self._retire(submission_id, consume=False)
            return True
        if entry.attempt_id != attempt_id:
            return False
        if outcome == "released":
            if entry.phase != "failed":
                return False
            self._retire(submission_id, consume=False)
            return True
        if entry.phase != "running":
            return False
        if outcome in ("complete", "unknown") and not dispatched:
            return False
        if outcome in ("failed", "unknown"):
            entry.phase = outcome
        else:
            self._retire(submission_id, consume=dispatched)
        return True

    def finish_continuation(self, submission_id: str, *, attempt_id: str) -> bool:
        """Retire a recovered tool run whose first provider call used the seed."""
        entry = self._reservations.get(submission_id)
        if (
            entry is None
            or entry.phase not in {"failed", "unknown"}
            or entry.attempt_id != attempt_id
        ):
            return False
        self._retire(submission_id, consume=True)
        return True

    def discard_unknown(self, submission_id: str, *, attempt_id: str) -> bool:
        """Explicit recovery discards ambiguous delivery without enabling resend."""
        entry = self._reservations.get(submission_id)
        if entry is None or entry.phase != "unknown" or entry.attempt_id != attempt_id:
            return False
        self._retire(submission_id, consume=True)
        return True

    def inspect(self) -> dict[str, int | bool]:
        """Return content-free editor and lifecycle status, never reserved bodies."""
        return {
            "next_revision": self._next_revision,
            "pinned_revision": self._pinned_revision,
            "next_enabled": bool(self._next_value and self._next_value.enabled),
            "pinned_enabled": bool(self._pinned_value and self._pinned_value.enabled),
            "next_leased": self._next_is_leased(),
            "reservation_count": len(self._reservations),
            "accepted_next_send_count": sum(
                entry.snapshot is not None and entry.snapshot.source == "next_send"
                for entry in self._reservations.values()
            ),
            "accepted_pinned_count": sum(
                entry.snapshot is not None and entry.snapshot.source == "pinned"
                for entry in self._reservations.values()
            ),
            "failed_count": sum(
                entry.phase == "failed" for entry in self._reservations.values()
            ),
            "unknown_count": sum(
                entry.phase == "unknown" for entry in self._reservations.values()
            ),
        }
