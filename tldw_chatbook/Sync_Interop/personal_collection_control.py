"""Consent and conflict review for separately selected native library products."""

from __future__ import annotations

from dataclasses import dataclass

from . import personal_collection_contract as contract
from .reading_content_control import _verify_review
from .reading_contract import ReadingBookmarkHold
from .reading_control import (
    ReadingAction,
    ReadingUnavailable,
    _digest,
    remote_selection,
)
from .reading_exchange import ReadingConflict, exchange


@dataclass(frozen=True, repr=False)
class LibraryProductAction:
    enrollment: ReadingAction
    review: bool = False

    @property
    def server(self):
        return self.enrollment.server

    @property
    def selected(self):
        return self.enrollment.selected is not None


def _selection_key(selection: dict, feature: str = contract.FEATURE) -> str:
    # Keep the original enrollment format when SQLite returns alphabetized JSON.
    fields = (
        "source",
        "user",
        "dataset",
        "owner_epoch",
        "enrollment",
        "device",
        "revision",
    )
    return _digest(feature, {name: selection[name] for name in fields})


def personal_collection_import_scope(app) -> dict | None:
    """Read active enrollment from sync state without opening the Collections database."""
    control = app.reading_bookmark_sync
    try:
        action = control.capture(feature=contract.FEATURE)
    except ReadingUnavailable:
        return None
    selected = action.selected
    if (
        not selected
        or not all(
            isinstance(selected.get(name), str) and selected[name]
            for name in ("user", "dataset", "owner_epoch")
        )
        or (
            selected.get("device"),
            selected.get("revision"),
            selected.get("enrollment"),
        )
        != (action.device, action.revision, action.enrollment)
    ):
        return None
    binding = control.home_binding(action, selected)
    bookmark_binding = None
    try:
        bookmarks = control.capture()
    except ReadingUnavailable:
        bookmarks = None
    if bookmarks and bookmarks.selected and bookmarks.selected == selected:
        bookmark_binding = control.home_binding(bookmarks, bookmarks.selected)
    return {
        "server": action.server,
        "principal": action.principal,
        "dataset": selected["dataset"],
        "binding": binding,
        "selection_key": _selection_key(selected),
        "bookmark_binding": bookmark_binding,
    }


async def perform_library_product(
    protocol, control, action, transport, identity, selection, selected, check, decision, *, source_owner=None
):
    """Use the reviewed home binding and retain conditional receipts on both products."""
    from . import (
        prompt_contract,
        research_chat_contract,
        research_chat_details,
        research_quick_note_contract,
        research_studio_contract,
        research_studio_transfer,
        workspace_contract,
    )

    enrollment = action.enrollment
    binding = control.home_binding(enrollment, selection)
    key = _selection_key(selection, protocol.FEATURE)
    if source_owner is not None:
        owner = source_owner
        if protocol is research_chat_details:
            singular, plural = "workspace conversation", "Research Chat details"
        elif protocol is research_chat_contract:
            singular, plural = "workspace conversation", "Research workspace Chat"
        elif protocol is research_studio_transfer:
            singular, plural = "Studio artifact", "Research Studio files"
        elif protocol is research_studio_contract:
            singular, plural = "Studio artifact", "Research Studio artifacts"
        elif protocol is research_quick_note_contract:
            singular, plural = "workspace Quick Notes", "Research Quick Notes"
        else:
            singular, plural = "workspace source list", "Research workspace sources"
    elif protocol is prompt_contract:
        from ..Prompt_Management.prompt_sync import PromptSync

        owner = PromptSync(control.app.prompts_db, binding, key, check)
        singular, plural = "prompt", "prompts and recipes"
    elif protocol is workspace_contract:
        from ..Workspaces.workspace_sync import WorkspaceSync

        owner = WorkspaceSync(control.app.workspace_registry_service, binding, key, check)
        singular, plural = "workspace", "owned workspaces"
    else:
        from ..Library.personal_collections import PersonalCollections

        owner = PersonalCollections(control.app.collections_capture_repository).for_sync(binding, key, check)
        singular, plural = "collection", "personal collections"
    epoch = selection["owner_epoch"]
    scope = {**identity, "owner_epoch": epoch}
    if enrollment.selected is None:
        if not owner.can_bind():
            raise ReadingUnavailable(
                f"This {singular} library is already linked to another home."
            )
        if not selected:
            actual_epoch, enabled = await remote_selection(
                transport,
                identity,
                enable=True,
                owner_epoch=epoch,
                route=protocol.ROUTE,
            )
            check()
            if not enabled or actual_epoch != epoch:
                raise ReadingUnavailable(
                    f"The home {singular} library changed during enrollment."
                )
        owner.select()
        if not control.app.sync_state_repository.select_library_product(
            feature=protocol.FEATURE,
            **enrollment.scope,
            dataset_id=enrollment.enrollment,
            device_id=enrollment.device,
            enrollment_revision=enrollment.revision,
            selection=selection,
            authorize=check,
        ):
            raise ReadingUnavailable(
                "The personal enrollment changed. Reopen Settings."
            )
        return f"{plural.capitalize()} enabled. Choose Sync {plural} to exchange them."
    if enrollment.selected != selection or not selected or not owner.selected():
        raise ReadingUnavailable(
            f"The {singular} library or its enrollment changed. Sync is paused."
        )
    if action.review:
        current = owner.reviews()
        if decision is None:
            return current
        reviewed, choice = decision
        if (
            choice not in ("local", "home")
            or (choice == "home" and reviewed.get("reason") == "missing_from_home")
            or reviewed not in current
            or not reviewed.get("actionable", True)
        ):
            raise ReadingUnavailable(
                f"The {singular} changed. Sync and review the current versions."
            )
        await _verify_review(transport, scope, reviewed, check, protocol=protocol)
        check()
        try:
            kwargs = {}
            if choice == "home" and hasattr(protocol, "download_files"):
                kwargs["files"] = await protocol.download_files(
                    transport, scope, reviewed["id"], reviewed["head"], reviewed["record"], check
                )
            status = owner.resolve(
                reviewed["id"], reviewed["head"], reviewed["witness"], choice, **kwargs
            )
        except ReadingBookmarkHold:
            status = "held"
        if status != "applied":
            raise ReadingUnavailable(
                f"The {singular} changed during review. Sync and review again."
            )
        return f"Saved the reviewed {singular}. Sync {plural} to share your choice."
    try:
        result = await exchange(
            owner, transport, **scope, check=check, protocol=protocol
        )
    except ReadingConflict:
        raise ReadingUnavailable(
            f"A {singular} changed on the home during the scan. Sync again to get its current version."
        ) from None
    message = f"{plural.capitalize()} sent {result.sent}, received {result.received}, held for review {result.held}."
    if result.home_local_only:
        message += f" {result.home_local_only} home records could not be transferred."
    return message
