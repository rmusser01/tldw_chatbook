"""Pure orchestration controller for the Console Inspector Tools section.

Zero Textual imports: every scheduling and persistence seam is injected so the
controller can be unit-tested with synchronous fakes and wired cleanly into
``ChatScreen``.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import inspect
from typing import Any

from tldw_chatbook.Chat.console_tool_inventory import (
    CORRUPT_OVERRIDES_WARNING,
    ConsoleToolInventorySnapshot,
    apply_overrides_to_snapshot,
)
from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
)


def _accepts_token_arg(fn: Callable[..., Any]) -> bool:
    """Return True when ``dispatch_save`` expects ``(overrides, save_token)``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    positional = [
        param
        for param in sig.parameters.values()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        param.kind is inspect.Parameter.VAR_POSITIONAL
        for param in sig.parameters.values()
    )
    return has_varargs or len(positional) >= 2


class ConsoleToolsInspectorController:
    """Event-driven refresh, monotonic landing, and save coordinator."""

    GATHER_WORKER_GROUP = "console-tools-inspector-gather"
    SAVE_WORKER_GROUP = "console-tools-inspector-save"

    def __init__(
        self,
        *,
        is_visible: Callable[[], bool],
        dispatch_gather: Callable[[int], Any],
        on_snapshot: Callable[[ConsoleToolInventorySnapshot], None],
        dispatch_save: Callable[..., Any] | None = None,
        on_save_error: Callable[[str], None] | None = None,
    ) -> None:
        """Initialize the Tools Inspector orchestrator with injected seams.

        Args:
            is_visible: Returns True only while both the Inspect rail and Tools
                disclosure are open.
            dispatch_gather: Dispatches an off-loop gather tagged with the
                supplied monotonic ``token``.
            on_snapshot: Paints a landed or optimistically updated snapshot on
                the UI thread.
            dispatch_save: Optional persistence seam receiving ``(overrides,
                save_token)`` (or ``(overrides,)``) to write off-loop and settle
                via :meth:`land_save`.
            on_save_error: Optional notification invoked when a save fails.
        """
        self._is_visible = is_visible
        self._dispatch_gather = dispatch_gather
        self._on_snapshot = on_snapshot
        self._dispatch_save = dispatch_save
        self._on_save_error = on_save_error

        self.snapshot = ConsoleToolInventorySnapshot(
            status="pending",
            surface_banner="",
        )
        self._has_landed = False
        self._stale_while_collapsed = False
        self._gather_token = 0
        self._override_epoch = 0
        self._gather_override_epoch = 0

        self._save_token = 0
        self._in_flight_save_token: int | None = None
        self._in_flight_save_overrides: ConsoleSessionToolOverrides | None = None
        self._queued_save_overrides: ConsoleSessionToolOverrides | None = None
        self._latest_overrides: ConsoleSessionToolOverrides | None = None
        self._failed_save_overrides: ConsoleSessionToolOverrides | None = None
        self._last_save_error: str | None = None

    @property
    def has_landed(self) -> bool:
        """Whether a gather snapshot has landed for the current scope."""
        return self._has_landed

    @property
    def active_save_token(self) -> int | None:
        """Currently in-flight persistence token, or ``None`` if idle."""
        return self._in_flight_save_token

    def reset_scope(self) -> None:
        """Clear loaded state when switching to another conversation/session."""
        self._gather_token += 1
        self._override_epoch += 1
        self._gather_override_epoch = self._override_epoch
        self._has_landed = False
        self._stale_while_collapsed = False
        self._in_flight_save_token = None
        self._in_flight_save_overrides = None
        self._queued_save_overrides = None
        self._latest_overrides = None
        self._failed_save_overrides = None
        self._last_save_error = None
        self.snapshot = ConsoleToolInventorySnapshot(
            status="pending",
            surface_banner="",
        )

    def restore_unsaved_override(
        self,
        overrides: ConsoleSessionToolOverrides,
        *,
        error: str,
    ) -> None:
        """Restore pending unsaved override + retry banner when re-entering a session."""
        self._override_epoch += 1
        self._latest_overrides = overrides
        self._failed_save_overrides = overrides
        self._last_save_error = error
        if self._has_landed:
            self.snapshot = dataclasses.replace(
                apply_overrides_to_snapshot(self.snapshot, overrides),
                save_error=error,
            )
            self._on_snapshot(self.snapshot)
            if self._on_save_error is not None:
                self._on_save_error(error)

    def request_refresh(
        self,
        reason: str = "manual",
        *,
        force: bool = False,
    ) -> int | None:
        """Request an off-loop inventory gather when the Tools section is visible.

        Args:
            reason: Event trigger label (``section_opened``, ``rail_opened``,
                ``session_changed``, ``workspace_changed``, etc.).
            force: Explicit user Refresh flag.

        Returns:
            Dispatched monotonic gather token, or ``None`` when collapsed.
        """
        del reason, force
        if not self._is_visible():
            self._stale_while_collapsed = True
            return None

        self._gather_token += 1
        token = self._gather_token
        self._gather_override_epoch = self._override_epoch
        self._dispatch_gather(token)
        return token

    def land_gather(
        self, token: int, snapshot: ConsoleToolInventorySnapshot
    ) -> bool:
        """Apply a gathered snapshot if ``token`` matches the newest dispatch.

        Args:
            token: Dispatch token returned by :meth:`request_refresh`.
            snapshot: Newly gathered tool inventory snapshot.

        Returns:
            True if accepted and painted, False if dropped as stale.
        """
        if token != self._gather_token:
            return False

        self._has_landed = True
        self._stale_while_collapsed = False

        landed = snapshot
        pending_ovr = (
            self._queued_save_overrides
            or self._in_flight_save_overrides
            or self._failed_save_overrides
        )
        newer_override = pending_ovr or (
            self._latest_overrides
            if self._override_epoch != self._gather_override_epoch
            else None
        )
        post_reset_recovery = (
            self._override_epoch > self._gather_override_epoch
            and newer_override is not None
            and not newer_override.blocks_send
        )
        if (
            newer_override is not None
            and landed.status in ("ready", "partial")
            and (
                landed.override_read_status != ToolOverrideReadStatus.CORRUPT
                or post_reset_recovery
            )
        ):
            was_corrupt = (
                landed.override_read_status == ToolOverrideReadStatus.CORRUPT
            )
            landed = apply_overrides_to_snapshot(landed, newer_override)
            if was_corrupt and post_reset_recovery:
                landed = dataclasses.replace(
                    landed,
                    warnings=tuple(
                        warning
                        for warning in landed.warnings
                        if warning != CORRUPT_OVERRIDES_WARNING
                    ),
                )

        if self._last_save_error is not None and landed.save_error is None:
            landed = dataclasses.replace(landed, save_error=self._last_save_error)

        self.snapshot = landed
        self._on_snapshot(self.snapshot)
        return True

    def apply_local_override(self, overrides: ConsoleSessionToolOverrides) -> None:
        """Update the current snapshot optimistically and queue serialized save.

        Multiple rapid calls while a save is in flight coalesce cleanly: only
        the newest override snapshot is persisted next once the active save
        completes via :meth:`land_save`.
        """
        self._override_epoch += 1
        self._latest_overrides = overrides
        self._last_save_error = None
        self._failed_save_overrides = None

        if self._has_landed:
            updated = apply_overrides_to_snapshot(self.snapshot, overrides)
            self.snapshot = dataclasses.replace(updated, save_error=None)
            self._on_snapshot(self.snapshot)

        if self._dispatch_save is None:
            return

        if self._in_flight_save_token is not None:
            self._queued_save_overrides = overrides
            return

        self._start_save(overrides)

    def _start_save(self, overrides: ConsoleSessionToolOverrides) -> None:
        assert self._dispatch_save is not None
        self._save_token += 1
        token = self._save_token
        self._in_flight_save_token = token
        self._in_flight_save_overrides = overrides
        try:
            if _accepts_token_arg(self._dispatch_save):
                self._dispatch_save(overrides, token)
            else:
                self._dispatch_save(overrides)
        except Exception as exc:  # noqa: BLE001 -- preserve strict override & surface error
            self.land_save(token, error=str(exc) or type(exc).__name__)

    def land_save(
        self,
        save_token: int,
        *,
        saved_overrides: ConsoleSessionToolOverrides | None = None,
        error: str | None = None,
    ) -> bool:
        """Settle an off-loop override save and flush any queued latest write.

        Args:
            save_token: Token assigned when ``dispatch_save`` was invoked.
            saved_overrides: Persisted overrides on success.
            error: Failure message when persistence failed.

        Returns:
            True if ``save_token`` matched the active save; False if stale.
        """
        if save_token != self._in_flight_save_token:
            return False

        in_flight_ovr = self._in_flight_save_overrides
        self._in_flight_save_token = None
        self._in_flight_save_overrides = None

        queued = self._queued_save_overrides
        self._queued_save_overrides = None

        if error is None:
            self._last_save_error = None
            self._failed_save_overrides = None
            resolved = saved_overrides or in_flight_ovr
            if queued is not None:
                self._start_save(queued)
                return True
            if self._has_landed and resolved is not None:
                self.snapshot = dataclasses.replace(
                    apply_overrides_to_snapshot(self.snapshot, resolved),
                    save_error=None,
                )
                self._on_snapshot(self.snapshot)
            elif self._has_landed and self.snapshot.save_error is not None:
                self.snapshot = dataclasses.replace(self.snapshot, save_error=None)
                self._on_snapshot(self.snapshot)
            return True

        # Save failed: if newer local overrides were queued meanwhile, flush latest next.
        if queued is not None:
            self._start_save(queued)
            return True

        # No newer queued write: keep stricter in-memory override active & expose retry.
        self._last_save_error = error
        self._failed_save_overrides = self._latest_overrides or in_flight_ovr
        if self._has_landed:
            self.snapshot = dataclasses.replace(self.snapshot, save_error=error)
            self._on_snapshot(self.snapshot)
        if self._on_save_error is not None:
            self._on_save_error(error)
        return True

    def retry_save(self) -> bool:
        """Re-dispatch the newest unsaved override after a failed save."""
        if self._dispatch_save is None or self._in_flight_save_token is not None:
            return False
        target = self._failed_save_overrides or self._latest_overrides
        if target is None:
            return False
        self._last_save_error = None
        if self._has_landed and self.snapshot.save_error is not None:
            self.snapshot = dataclasses.replace(self.snapshot, save_error=None)
            self._on_snapshot(self.snapshot)
        self._start_save(target)
        return True

    def clear_detached_save_error(
        self, saved_overrides: ConsoleSessionToolOverrides | None = None
    ) -> None:
        """Clear a restored save error once a detached background save settles."""
        if self._in_flight_save_token is not None:
            return
        self._last_save_error = None
        self._failed_save_overrides = None
        if self._has_landed:
            updated = (
                apply_overrides_to_snapshot(self.snapshot, saved_overrides)
                if saved_overrides is not None
                else self.snapshot
            )
            if updated is not self.snapshot or updated.save_error is not None:
                self.snapshot = dataclasses.replace(updated, save_error=None)
                self._on_snapshot(self.snapshot)

    def collapsed_header_summary(
        self, overrides: ConsoleSessionToolOverrides | None = None
    ) -> str:
        """Compute right-aligned summary text for the Tools section header.

        Never fabricates ``"0/0"`` before inventory has landed for the scope.
        """
        active_ovr = overrides or self._latest_overrides
        if active_ovr is not None and (
            active_ovr.read_status == ToolOverrideReadStatus.CORRUPT
        ):
            return "Recovery required"

        if not self._has_landed or self.snapshot.status == "pending":
            if active_ovr is not None and active_ovr.disabled_tools:
                return f"{len(active_ovr.disabled_tools)} disabled"
            return ""

        if self.snapshot.override_read_status == ToolOverrideReadStatus.CORRUPT:
            return "Recovery required"

        if self.snapshot.status == "unavailable":
            if active_ovr is not None:
                if active_ovr.disabled_tools:
                    return f"{len(active_ovr.disabled_tools)} disabled"
                return "Unavailable"
            if self.snapshot.override_count > 0:
                return f"{self.snapshot.override_count} disabled"
            return "Unavailable"

        summary = f"{self.snapshot.active_count}/{self.snapshot.toggleable_count} active"
        if self.snapshot.override_count > 0:
            summary = f"{summary} · {self.snapshot.override_count} off"
        return summary
