"""One entry point for owner-verified comparisons and enrolled sync retries."""

from __future__ import annotations

import asyncio
import json

from ..Workflows_Modules.library import ChoiceModal
from . import manual_sync, reading_sync

_FAMILIES = (
    ("Notes", "notes"),
    ("Chat", "chat"),
    ("Media", "media"),
    ("Reading List", "content"),
    ("Personal collections", "personal-collections"),
    ("Prompts and recipes", "prompts"),
    ("Research workspaces", "research"),
)
_GUIDANCE = {
    "notes": "Compare Database Notes after sync pauses. This checks permanent deletions first. If recovery is paused, ask the operator to recover the independent deletion ledger.",
    "chat": "Compare conversation changes. Let Undo finish and check attachment permissions before retrying. Messages with missing history stay on hold.",
    "media": "Compare records. Choosing the home copy may download and replace the managed original. Restore missing originals before retrying.",
    "content": "Compare Reading List content or retry the enrolled content or bookmarks separately.",
    "personal-collections": "Review personal collections. The legacy library stays unchanged.",
    "prompts": "Review changes to your personal prompts and recipes.",
    "research": "Changes to a shared workspace you own may be visible to collaborators. Retry any missing sources or linked Notes first.",
}
_CHOICES = {
    "home": "Replace this device’s copy with the home version",
    "local": "Keep this device’s version and send on next sync",
    "adopt": "Link these identical Notes",
    "keep_both": "Keep both Notes as separate records",
}


async def _status(screen, family: str) -> str:
    """Only display a last result for the currently authorized target."""
    try:
        if family in ("notes", "chat", "media"):
            control = screen.app_instance.manual_sync_control_service
            scope = await manual_sync.active_scope(screen)
            preview = await asyncio.to_thread(control.preview, **scope)
            rows = dict(manual_sync.product_rows(preview))
            return rows.get(f"Last automatic {family.title()} run") or rows.get(
                {
                    "notes": "Database Notes sync",
                    "media": "Media file sync details",
                    "chat": "Chat sync details",
                }[family],
                "",
            )
        name = {
            "content": "reading",
            "personal-collections": "collections",
            "prompts": "prompts",
            "research": "research",
        }[family]
        purpose = "automatic-" + (
            "personal-collections" if name == "collections" else name
        )
        schedule = await asyncio.to_thread(reading_sync._capture, screen, purpose)
        last = getattr(
            screen.app_instance.reading_bookmark_sync, "last_automatic_" + name, None
        )
        if schedule.active and last and last[0] == schedule.target:
            return last[1]
        if schedule.grant and not schedule.active:
            return (
                "Automatic sync is paused. Check the connection and selected libraries."
            )
    except Exception:
        # Manual recovery remains available even if automatic sync has no selection.
        pass
    return ""


async def open_sync_recovery_dialog(screen) -> None:
    """Route one explicit action without activating a new library."""
    app = screen.app
    family = await app.push_screen_wait(
        ChoiceModal(
            "Review and recover sync",
            _FAMILIES,
            detail="Choose a library. If the home was rolled back, recover its latest history before retrying. Escape cancels.",
        )
    )
    if not family:
        return
    purpose = family
    title = next(label for label, key in _FAMILIES if key == family)
    if family == "research":
        parts = tuple(
            (label, key) for label, key, _ in reading_sync.WORKSPACE_SYNC_ACTIONS
        )
        purpose = await app.push_screen_wait(ChoiceModal(title, parts))
        if not purpose:
            return
        title = next(label for label, key in parts if key == purpose)
    options = (("Compare pending changes…", "compare"), ("Retry sync…", "retry"))
    if family == "content":
        options = (
            options[0],
            ("Retry Reading List content…", "retry"),
            ("Retry bookmarks…", "bookmarks"),
        )
    status = await _status(screen, family)
    if not screen.is_mounted or app.screen is not screen:
        return
    detail = _GUIDANCE[family]
    if status:
        detail = f"{status}\n\n{detail}"
    operation = await app.push_screen_wait(
        ChoiceModal(title, options, detail=detail, scroll_detail=True)
    )
    if not operation or not screen.is_mounted or app.screen is not screen:
        return
    if family in ("notes", "chat", "media"):
        if operation == "retry":
            await manual_sync.confirm_action(screen, "sync_" + family)
        else:
            await _compare_native(screen, family, title)
        return
    if operation == "compare":
        purpose = "review" if family == "content" else purpose + "-review"
    elif operation == "bookmarks":
        purpose = "bookmarks"
    await reading_sync.open_reading_dialog(screen, purpose, retry_only=True)


async def _compare_native(screen, family: str, title: str) -> None:
    app = screen.app
    try:
        control = screen.app_instance.manual_sync_control_service
    except AttributeError:
        control = None
    if not control or screen._manual_sync_run_in_flight:
        app.notify("Wait for sync to be ready and try again.", severity="warning")
        return
    try:
        scope = await manual_sync.active_scope(screen)
        preview = await asyncio.to_thread(control.preview, **scope)
        target = getattr(preview, family + "_target")
        if not target or not getattr(preview, family + "_enabled"):
            app.notify("Select an enrolled library in Sync first.", severity="warning")
            return
        review = await control.review_native(family, target, **scope)
        if not screen.is_mounted or app.screen is not screen:
            return
        if review is None:
            app.notify("No comparison available. Retry sync to check for changes.")
            return
        copies = "\n\n".join(
            label
            + "\n"
            + json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True)
            for label, record in (("This device", review.local), ("Home", review.home))
        )
        labels = dict(_CHOICES)
        if family == "chat" and review.home.get("deleted"):
            labels["home"] = "Apply the home deletion on this device"
        if review.local.get("in_trash") or review.local.get("deleted"):
            labels["local"] = "Send this device’s deletion on next sync"
        choice = await app.push_screen_wait(
            ChoiceModal(
                f"Compare {title}",
                (("Leave unresolved", "cancel"),)
                + tuple((labels[key], key) for key in review.choices),
                detail=f"Home server · {scope['server_profile_id']}\n\n{copies}",
                scroll_detail=True,
            )
        )
        if (
            choice not in review.choices
            or not screen.is_mounted
            or app.screen is not screen
        ):
            return
        if (
            control is not screen.app_instance.manual_sync_control_service
            or scope != await manual_sync.active_scope(screen)
        ):
            manual_sync.selection_changed(screen)
            return
        await control.review_native(family, target, decision=(review, choice), **scope)
    except Exception:
        app.notify(
            "Could not verify both versions. Check the connection and home history, then retry sync and compare again.",
            severity="warning",
        )
        return
    app.notify("Sync decision recorded. Retry sync to continue.")
    screen._refresh_manual_sync_rows()
