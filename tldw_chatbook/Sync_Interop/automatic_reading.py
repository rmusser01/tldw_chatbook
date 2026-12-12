"""Per-device scheduling of an already enrolled personal Reading List."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json

from .reading_contract import FEATURE
from .reading_control import (
    ReadingAction,
    ReadingContentAction,
    ReadingSyncControl,
    ReadingUnavailable,
    _digest,
    reading_worker_connections,
)


@dataclass(frozen=True, repr=False)
class ReadingSchedule:
    """Local confirmation pinned to the observed session, selection and consent."""

    bookmarks: ReadingAction
    content: bool
    grant: str | None

    @property
    def server(self) -> str:
        return self.bookmarks.server

    def target(self, *, content: bool) -> str:
        """The native source includes the account, workspace, stores and restore generation."""
        action = self.bookmarks
        return _digest(
            FEATURE,
            action.source,
            action.enrollment,
            action.revision,
            action.device,
            json.dumps(action.selected, sort_keys=True, separators=(",", ":")),
            content,
        )

    def approved_action(self) -> ReadingAction | ReadingContentAction | None:
        """A later manual content selection never broadens a bookmark-only grant."""
        if self.grant == self.target(content=False):
            return self.bookmarks
        if self.content and self.grant == self.target(content=True):
            return ReadingContentAction(self.bookmarks, selected=True)
        return None


def capture(control: ReadingSyncControl) -> ReadingSchedule:
    """Describe local selections without negotiating with the server."""
    selection = control.capture_content()
    action, metadata = control._capture_profile(FEATURE)
    if action != selection.bookmarks:
        raise ReadingUnavailable("The Reading List changed. Open Settings again.")
    return ReadingSchedule(
        action, selection.selected, metadata.get("automatic_reading")
    )


def configure(control: ReadingSyncControl, confirmed: ReadingSchedule) -> str:
    """Save or remove only the confirmed schedule without changing sync cursors."""
    app = control.app
    with app.manual_sync_control_service._producer_lifetime.operation():
        current = capture(control)
        action = current.bookmarks
        enabled = current.grant is None
        target = current.target(content=current.content) if enabled else current.grant
        if current != confirmed or not app.sync_state_repository.set_automatic_product(
            {
                **action.scope,
                "device_id": action.device,
                "dataset_id": action.enrollment,
                "updated_at": action.revision,
                "dry_run_metadata": {FEATURE: action.selected},
            },
            product="reading",
            target=target,
            enabled=enabled,
        ):
            raise ReadingUnavailable(
                "The Reading List selection changed. Review it again."
            )
        control.automatic_reading_last = None
        if enabled:
            return "Automatic Reading List sync is on for this device."
        return "Automatic Reading List sync stopped. Manual sync remains available."


def poll(control: ReadingSyncControl) -> str | None:
    """Run in a worker thread. Never enable an owner, resolve reviews or log payloads."""
    app = control.app
    with app.manual_sync_control_service._producer_lifetime.operation():
        if (
            not app.sync_state_repository.has_automatic_product("reading")
            or getattr(app, "collections_capture_repository", None) is None
            or app.reading_bookmark_sync is not control
        ):
            return None
        with reading_worker_connections(app, content=True):
            try:
                current = capture(control)
            except ReadingUnavailable:
                return None
            action = current.approved_action()
            if action is None:
                return None
            try:
                message = asyncio.run(
                    control.perform(action, automatic_grant=current.grant)
                )
            except Exception:
                message = "Reading List sync paused. The next check will retry."
            control.automatic_reading_last = (current.grant, message)
            return message
