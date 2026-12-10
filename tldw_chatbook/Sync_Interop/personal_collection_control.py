"""Device consent, manual exchange and conflict review for editable personal collections."""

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
class PersonalCollectionsAction:
    enrollment: ReadingAction
    review: bool = False

    @property
    def server(self):
        return self.enrollment.server

    @property
    def selected(self):
        return self.enrollment.selected is not None


def _selection_key(selection: dict) -> str:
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
    return _digest(contract.FEATURE, {name: selection[name] for name in fields})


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


async def perform_personal_collections(
    control, action, transport, identity, selection, selected, check, decision
):
    """Use the reviewed home binding and retain conditional receipts on both products."""
    from ..Library.personal_collections import PersonalCollections

    enrollment = action.enrollment
    owner = PersonalCollections(control.app.collections_capture_repository).for_sync(
        control.home_binding(enrollment, selection), _selection_key(selection), check
    )
    epoch = selection["owner_epoch"]
    scope = {**identity, "owner_epoch": epoch}
    if enrollment.selected is None:
        if not owner.can_bind():
            raise ReadingUnavailable(
                "This personal collection library is already linked to another home."
            )
        if not selected:
            actual_epoch, enabled = await remote_selection(
                transport,
                identity,
                enable=True,
                owner_epoch=epoch,
                route=contract.ROUTE,
            )
            check()
            if not enabled or actual_epoch != epoch:
                raise ReadingUnavailable(
                    "The home collection library changed during enrollment."
                )
        owner.select()
        if not control.app.sync_state_repository.select_collections_product(
            feature=contract.FEATURE,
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
        return "Personal collections enabled. Choose Sync personal collections to exchange them."
    if enrollment.selected != selection or not selected or not owner.selected():
        raise ReadingUnavailable(
            "The personal collection library or its enrollment changed. Sync is paused."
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
                "The collection changed. Sync and review the current versions."
            )
        await _verify_review(transport, scope, reviewed, check, protocol=contract)
        check()
        try:
            status = owner.resolve(
                reviewed["id"], reviewed["head"], reviewed["witness"], choice
            )
        except ReadingBookmarkHold:
            status = "held"
        if status != "applied":
            raise ReadingUnavailable(
                "The collection changed during review. Sync and review again."
            )
        return "Saved the reviewed collection. Sync personal collections to share your choice."
    try:
        result = await exchange(
            owner, transport, **scope, check=check, protocol=contract
        )
    except ReadingConflict:
        raise ReadingUnavailable(
            "A collection changed on the home during the scan. Sync again to get its current version."
        ) from None
    return f"Personal collections sent {result.sent}, received {result.received}, held for review {result.held}."
