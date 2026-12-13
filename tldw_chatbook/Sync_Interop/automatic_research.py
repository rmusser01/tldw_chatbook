"""Device approval and ordered dispatch for the enrolled Research workspace owners."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..DB.base_db import operation_owned_connection
from .sync_state_repository import automatic_profile_reads
from .reading_control import (
    ReadingAction,
    ReadingUnavailable,
    _digest,
    _file_identity,
    _session,
)
from .research_chat_contract import DETAILS_FEATURE, FEATURE as CHAT
from .research_quick_note_contract import FEATURE as QUICK_NOTES
from .research_source_contract import FEATURE as SOURCES
from .research_studio_contract import FEATURE as STUDIO
from .research_studio_files import FEATURE as FILES
from .workspace_contract import FEATURE as WORKSPACES

if TYPE_CHECKING:
    from .reading_control import ReadingSyncControl


@dataclass(frozen=True, repr=False)
class ResearchSchedule:
    """One observed selection. Only the target digest is persisted as consent."""

    enrollment: ReadingAction
    features: tuple[str, ...]
    target: str | None
    grant: str | None

    @property
    def server(self) -> str:
        return self.enrollment.server

    @property
    def active(self) -> bool:
        return self.target is not None and self.grant == self.target


def capture(control: ReadingSyncControl) -> ResearchSchedule:
    """Bind all selected categories to the same workspace enrollment and native stores."""
    parent, metadata = control._capture_profile(WORKSPACES, local_status=True)
    if not parent.selected:
        raise ReadingUnavailable(
            "Enable owned workspaces before starting automatic Research sync."
        )
    selected = parent.selected
    features = tuple(
        key
        for key in (
            WORKSPACES,
            SOURCES,
            CHAT,
            DETAILS_FEATURE,
            QUICK_NOTES,
            STUDIO,
            FILES,
        )
        if key in metadata
    )
    if (
        any(metadata[key] != selected for key in features)
        or selected.get("enrollment") != parent.enrollment
        or selected.get("revision") != parent.revision
        or selected.get("device") != parent.device
        or (DETAILS_FEATURE in features and CHAT not in features)
        or (FILES in features and STUDIO not in features)
    ):
        raise ReadingUnavailable("Review the workspace selections for this enrollment.")
    app = control.app
    grant = metadata.get("automatic_research")
    # Revocation is local. It must still work while a dependent library is
    # unavailable or the selected home cannot be reached.
    try:
        if app.runtime_policy.snapshot()[0].server_reachability == "unreachable":
            raise ReadingUnavailable(
                "Reconnect to the home before starting Research sync."
            )
        notes = (
            _file_identity(app.chachanotes_db)
            if CHAT in features or QUICK_NOTES in features
            else None
        )
        media = _file_identity(app.media_db) if SOURCES in features else None
    except (OSError, ReadingUnavailable):
        if grant is not None:
            return ResearchSchedule(parent, features, None, grant)
        raise ReadingUnavailable(
            "Check the home connection and selected libraries before starting Research sync."
        ) from None

    # Runtime revisions change across startup and source switches. The durable
    # grant pins the credential itself, while each action still pins its session.
    context = app.server_context_provider.get_active_context()
    target = _digest(
        "automatic_research",
        parent.server,
        parent.principal,
        parent.workspace,
        selected,
        features,
        _session(context, None),
        notes,
        media,
        metadata.get("manual_database_notes") if QUICK_NOTES in features else None,
        metadata.get("manual_media") if SOURCES in features else None,
    )
    return ResearchSchedule(parent, features, target, grant)


def configure(control: ReadingSyncControl, schedule: ResearchSchedule) -> str:
    """Apply only the choice displayed in the confirmation dialog."""
    parent = schedule.enrollment
    state = control.app.sync_state_repository
    with control.app.manual_sync_control_service._producer_lifetime.operation():
        changed = state.set_automatic_library(
            product="research",
            **parent.scope,
            device_id=parent.device,
            dataset_id=parent.enrollment,
            enrollment_revision=parent.revision,
            target=schedule.target if schedule.grant is None else None,
            authorize=lambda: capture(control) == schedule,
        )
    if not changed:
        raise ReadingUnavailable("Research sync settings changed. Review them again.")
    control.last_automatic_research = None
    if schedule.grant is not None:
        return "Automatic Research sync stopped. Manual sync is still available."
    return (
        "Automatic Research sync is on. The next check will exchange your selections."
    )


def poll(control: ReadingSyncControl) -> str | None:
    """Run on a worker thread and retire only this pass's database handles."""
    if not control._research_poll_lock.acquire(blocking=False):
        return None
    try:
        app = control.app
        with ExitStack() as stack:
            # Cover local capture and final handle retirement as well as each
            # native exchange, even if the app cancels its await of this thread.
            stack.enter_context(
                app.manual_sync_control_service._producer_lifetime.operation()
            )
            stack.enter_context(automatic_profile_reads(app.sync_state_repository))
            if not app.sync_state_repository.has_automatic_product("research"):
                return None
            stack.enter_context(
                operation_owned_connection(app.workspace_registry_service.db)
            )
            try:
                schedule = capture(control)
            except ReadingUnavailable:
                return None
            if not schedule.active:
                return None
            if CHAT in schedule.features or QUICK_NOTES in schedule.features:
                stack.enter_context(operation_owned_connection(app.chachanotes_db))
            if SOURCES in schedule.features:
                stack.enter_context(operation_owned_connection(app.media_db))
            return asyncio.run(_exchange(control, schedule))
    finally:
        control._research_poll_lock.release()


async def _exchange(
    control: ReadingSyncControl, schedule: ResearchSchedule
) -> str | None:
    app = control.app
    features = schedule.features
    stages = (
        (WORKSPACES, "Workspaces", control.capture_workspaces),
        (SOURCES, "Sources", control.capture_research_sources),
        (
            DETAILS_FEATURE if DETAILS_FEATURE in features else CHAT,
            "Chat",
            control.capture_research_chat,
        ),
        (QUICK_NOTES, "Quick Notes", control.capture_quick_notes),
        (
            FILES if FILES in features else STUDIO,
            "Studio",
            control.capture_research_studio,
        ),
    )

    def approved() -> bool:
        return app.reading_bookmark_sync is control and capture(control) == schedule

    messages = []
    for feature, label, prepare in stages:
        if feature not in features:
            continue
        try:
            if not approved():
                return None
            action = prepare()
            # A concurrent enable can turn a text action into a file action.
            # Never dispatch an enrollment or a different owner's selection.
            if action.enrollment != replace(schedule.enrollment, feature=feature):
                return None
            messages.append(await control.perform(action, admit=approved))
        except Exception:
            # A missing dependency or busy owner must not block unrelated
            # content. Never put request details or exception text in Settings.
            messages.append(f"{label} unavailable. Will retry.")
    result = "\n".join(messages)
    if schedule.target is not None:
        control.last_automatic_research = (schedule.target, result)
    return result
