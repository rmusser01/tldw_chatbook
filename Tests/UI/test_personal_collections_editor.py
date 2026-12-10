"""Exercise the named collection editor through the mounted Library route."""

import pytest
from textual.widgets import Button, Input, OptionList, Static, TextArea

from Tests.UI.test_library_collection_browse_journeys import _show_pane
from Tests.UI.test_library_collection_reader_journeys import _seed
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _build_test_app,
    _wait_for_library_shell,
    _wait_for_selector,
)
from Tests.UI.test_library_skill_editor_journeys import _activate
from tldw_chatbook.Library.personal_collections import personal_collections_for_app

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def _press(dialog, pilot, name):
    button = await _wait_for_selector(dialog, pilot, f"#pc-{name}")
    assert isinstance(button, Button) and not button.disabled
    button.focus()
    await pilot.press("enter")
    await pilot.pause()


async def _enter(host, pilot):
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    await screen._select_library_rail_row("browse-collections")
    await _wait_for_selector(screen, pilot, "#library-collections-reader-shell")
    await _show_pane(screen, host, pilot, "library")
    label = "My collections" if host.size.width <= 80 else "Personal collections"
    await _activate(screen, host, pilot, "#library-personal-collections", label)
    await _wait_for_selector(host.screen, pilot, "#pc-new")
    return host.screen


async def test_short_pages_use_actual_row_counts_in_both_directions(monkeypatch):
    from tldw_chatbook.Library.personal_collections import PersonalCollections
    from tldw_chatbook.Sync_Interop.personal_collection_contract import new_record

    app, _, _ = await _seed()
    owner = personal_collections_for_app(app)
    for name in ("Alpha", "Beta", "Gamma", "Delta"):
        owner.create(new_record(name))
    read = PersonalCollections.list_page
    starts = []

    def bounded_page(self, *, limit, offset):
        starts.append(offset)
        return read(self, limit=2 if offset == 0 else 1, offset=offset)

    monkeypatch.setattr(PersonalCollections, "list_page", bounded_page)
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=(100, 36)) as pilot:
        dialog = await _enter(host, pilot)
        for action in ("next", "next", "previous", "previous"):
            await _press(dialog, pilot, action)
        assert starts == [0, 2, 3, 2, 0]


async def test_create_edit_members_archive_and_restore_from_library():
    app = _build_test_app()
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=(100, 36)) as pilot:
        dialog = await _enter(host, pilot)
        await _press(dialog, pilot, "new")
        dialog.query_one("#pc-name", Input).value = "Research"
        dialog.query_one("#pc-description", TextArea).text = "Two sources"
        for kind, title in [("note", "Alpha"), ("media", "Beta")]:
            dialog.query_one("#pc-type", Input).value = kind
            dialog.query_one("#pc-label", Input).value = title
            if kind == "note":
                dialog.query_one("#pc-target", Input).value = "scoped-note-1"
            await _press(dialog, pilot, "add")
        await _press(dialog, pilot, "up")
        await _press(dialog, pilot, "save")
        owner = personal_collections_for_app(app)
        (row,) = owner.list_page()["items"]
        assert row["record"]["description"] == "Two sources"
        assert [m["title"] for m in row["record"]["members"]] == ["Beta", "Alpha"]
        await _press(dialog, pilot, "edit")
        dialog.query_one("#pc-name", Input).value = "Renamed"
        dialog.query_one("#pc-members", OptionList).highlighted = 0
        await _press(dialog, pilot, "remove")
        await _press(dialog, pilot, "save")
        await _press(dialog, pilot, "archive")
        assert owner.get(row["id"])["record"]["archived"] is True
        await _press(dialog, pilot, "archive")
        record = owner.get(row["id"])["record"]
        assert record["archived"] is False
        assert record["name"] == "Renamed"
        assert [m["title"] for m in record["members"]] == ["Alpha"]
        assert record["members"][0]["target"] == {
            "domain": "notes.note",
            "object": "scoped-note-1",
        }


async def test_compact_editor_retains_a_draft_through_revision_conflict():
    from tldw_chatbook.Sync_Interop.personal_collection_contract import new_record

    app, _, _ = await _seed()
    owner = personal_collections_for_app(app)
    owner.create(new_record("Shared title"))
    owner.create(new_record("Shared title"))
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=(80, 24)) as pilot:
        dialog = await _enter(host, pilot)
        choices = dialog.query_one("#pc-list", OptionList)
        assert choices.option_count == 2
        choices.highlighted = 1
        await pilot.pause()
        await _press(dialog, pilot, "edit")
        row = owner.list_page()["items"][1]
        owner.replace(
            row["id"], row["revision"], {**row["record"], "name": "Other device"}
        )
        dialog.query_one("#pc-name", Input).value = "My draft"
        await _press(dialog, pilot, "save")
        assert dialog.query_one("#pc-name", Input).value == "My draft"
        assert dialog.query_one("#pc-save", Button).disabled
        await _press(dialog, pilot, "reload")
        assert dialog.query_one("#pc-name", Input).value == "Other device"
        assert {r["record"]["name"] for r in owner.list_page()["items"]} == {
            "Shared title",
            "Other device",
        }


async def test_review_cancel_stale_review_and_import_keep_the_original(monkeypatch):
    app, _, _ = await _seed()
    database = app.collections_capture_repository.db
    date = "2026-12-01T00:00:00Z"
    with database.transaction() as db:
        db.execute(
            "INSERT INTO library_collections VALUES (?, ?, ?, ?, ?, ?)",
            ("old", "Field notes", "Before", date, date, date),
        )
        db.execute(
            "INSERT INTO library_collection_items VALUES (?, ?, ?, ?, ?, ?)",
            ("ref", "old", "other", "device-only", "Missing map", date),
        )
        db.execute(
            "INSERT INTO library_collection_items VALUES (?, ?, ?, ?, ?, ?)",
            ("note-ref", "old", "note", "local-note", "Notebook", date),
        )
    host = LibraryProductionCSSHarness(app)
    async with host.run_test(size=(100, 36)) as pilot:
        dialog = await _enter(host, pilot)
        await _press(dialog, pilot, "review")
        text = str(dialog.query_one("#pc-preview", Static).content)
        assert "Field notes" in text and "Archived" in text and "Missing map" in text
        assert "Unresolved" in text and "device-only" not in text
        await _press(dialog, pilot, "cancel-import")
        owner = personal_collections_for_app(app)
        assert owner.list_page()["total"] == 0
        await _press(dialog, pilot, "review")
        with database.transaction() as db:
            db.execute(
                "UPDATE library_collections SET description=? WHERE collection_id=?",
                ("Now reviewed", "old"),
            )
        await _press(dialog, pilot, "confirm-import")
        assert "Now reviewed" in str(dialog.query_one("#pc-preview", Static).content)
        assert owner.list_page()["total"] == 0
        await _press(dialog, pilot, "confirm-import")
        (row,) = owner.list_page()["items"]
        assert row["record"]["archived"]
        assert all(m["target"] is None for m in row["record"]["members"])
        from tldw_chatbook.Library.personal_collection_targets import _Snapshot

        target = {"domain": "notes.note", "object": "portable-note"}
        monkeypatch.setattr(
            _Snapshot,
            "resolve",
            lambda _, db, kind, uid: target if kind == "note" else None,
        )
        await _press(dialog, pilot, "review")
        text = str(dialog.query_one("#pc-preview", Static).content)
        assert (
            "Notebook" in text and "Ready to link" in text and "portable-note" in text
        )
        await _press(dialog, pilot, "cancel-import")
        assert owner.get(row["id"]) == row
        await _press(dialog, pilot, "review")
        await _press(dialog, pilot, "confirm-import")
        assert "Linked 1 reference." in str(
            dialog.query_one("#pc-status", Static).content
        )
        assert [m["target"] for m in owner.get(row["id"])["record"]["members"]] == [
            target,
            None,
        ]
        with database.transaction() as db:
            assert (
                db.execute(
                    "SELECT source_id FROM library_collection_items WHERE membership_id=?",
                    ("ref",),
                ).fetchone()[0]
                == "device-only"
            )
