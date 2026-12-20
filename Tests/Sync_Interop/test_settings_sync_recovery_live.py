"""Resolve offline edits via the owners used in Settings, then resume both ways."""

import asyncio

import pytest

from Tests.Sync_Interop import test_seven_family_recovery_live as recovery

pytestmark = recovery.pytestmark
reading_home = recovery.reading_home
isolated_replica_keys = recovery.isolated_replica_keys
app_sqlite_helper = recovery.app_sqlite_helper


async def choose_in_settings(replica):
    """Exercise each entry through the real Settings buttons and comparison dialogs."""
    from textual.widgets import Button, OptionList
    from Tests.UI.library_quit_guard_support import _until
    from tldw_chatbook.UI.Workflows_Modules.library import ChoiceModal

    async with replica.device.screen("settings") as (screen, pilot):
        app = screen.app

        async def pick(key):
            def ready():
                modal = app.screen
                return (
                    isinstance(modal, ChoiceModal)
                    and key in [value for _, value in modal.choices]
                    and any(widget.is_mounted for widget in modal.query(OptionList))
                )

            await _until(pilot, ready, f"Settings recovery {family} {key}")
            modal = app.screen
            if key == "home":
                assert "Offline edit" in modal.detail and "Home edit" in modal.detail
            options = modal.query_one(OptionList)
            options.highlighted = [v for _, v in modal.choices].index(key)
            options.action_select()

        for family in (
            "notes",
            "chat",
            "media",
            "content",
            "personal-collections",
            "prompts",
            "research",
        ):
            screen.query_one("#settings-sync-recovery", Button).press()
            await pick(family)
            if family == "research":
                await pick("owned-workspaces")
            await pick("compare")
            if family not in ("notes", "chat", "media"):
                await pick("0")
            await pick("home")
            await _until(pilot, lambda: app.screen is screen, "Return to Settings")
            await app.workers.wait_for_complete()


async def keep_offline_edits(b):
    service = b.app.manual_sync_control_service
    scope = b.device.scope
    preview = await asyncio.to_thread(service.preview, **scope)
    for family in ("notes", "chat", "media"):
        target = getattr(preview, family + "_target")
        review = await service.review_native(family, target, **scope)
        assert review is not None, family
        field = "content" if family == "notes" else "title"
        assert (
            review.local[field] == "Offline edit" and review.home[field] == "Home edit"
        )
        await service.review_native(family, target, decision=(review, "local"), **scope)
    for purpose in (
        "review",
        "personal-collections-review",
        "prompts-review",
        "owned-workspaces-review",
    ):
        [row] = await b.lib.run(purpose)
        await b.lib.run(purpose, (row, "local"))


@pytest.mark.parametrize("reading_home", ["all_libraries"], indirect=True)
@pytest.mark.parametrize("choice", ["home", "local"])
@pytest.mark.timeout(1800)
async def test_review_then_sync_both_ways(reading_home, tmp_path, monkeypatch, choice):
    home, url, key = reading_home
    async with recovery.paired(tmp_path, monkeypatch, home, url, key) as (a, b, ids):
        recovery.edit_all(a, ids, "Home edit")
        recovery.edit_all(b, ids, "Offline edit")
        await a.poll()
        recovery.check_home(home, ids, "Home edit")
        result = await b.poll()
        assert result["database_notes"].status == "conflict", result[
            "database_notes"
        ].user_message
        recovery.check_device(b, ids, "Offline edit")
        if choice == "home":
            await choose_in_settings(b)
        else:
            await keep_offline_edits(b)
        await b.poll()
        winner = "Home edit" if choice == "home" else "Offline edit"
        recovery.check_device(b, ids, winner)
        recovery.check_home(home, ids, winner)
        await a.poll()
        recovery.check_device(a, ids, winner)
        recovery.edit_all(b, ids, "From second")
        await b.poll()
        recovery.check_home(home, ids, "From second")
        await a.poll()
        recovery.check_device(a, ids, "From second")
        recovery.edit_all(a, ids, "From first")
        await a.poll()
        recovery.check_home(home, ids, "From first")
        await b.poll()
        recovery.check_device(b, ids, "From first")
