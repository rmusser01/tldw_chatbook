"""Tests for LocalCalendarDB (SQLiteStoreKernel + PR #3019 schema + recovery)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tldw_chatbook.Calendar_Interop.errors import (
    CalendarItemNotFound,
    CalendarNotFound,
    CalendarValidationError,
)
from tldw_chatbook.Calendar_Interop.local_calendar_db import LocalCalendarDB
from tldw_chatbook.Calendar_Interop.recovery import recovery_adapters


def test_open_is_side_effect_free_and_passes_foreign_key_check(tmp_path):
    db_path = tmp_path / "tldw_chatbook_calendar.db"
    db = LocalCalendarDB(db_path)
    try:
        assert db.list_calendars() == []
        with db.transaction() as conn:
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
            row = conn.execute(
                "SELECT value FROM local_calendar_schema_meta WHERE key='schema_version'"
            ).fetchone()
            assert row["value"] == "1"
    finally:
        db.close()


def test_crud_recurrence_annotations_tag_overlays_and_links(tmp_path):
    db = LocalCalendarDB(tmp_path / "cal.db")
    try:
        cal = db.create_calendar(name="Personal", timezone="America/Los_Angeles")
        item = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Weekly Sync",
            start_at="2026-12-08T17:00:00+00:00",
            end_at="2026-12-08T18:00:00+00:00",
            timezone="America/Los_Angeles",
            local_tags=["team"],
        )
        rec = db.upsert_recurrence(
            item.id, rrule="FREQ=WEEKLY;BYDAY=TU", exdate=["2026-12-22T17:00:00+00:00"]
        )
        assert db.list_recurrences_for_items([item.id])[item.id].id == rec.id

        # Empty-body tag overlay stays separate from authored annotations
        db.set_actor_local_tags(item.id, author_user_id=1, tags=["focus", "team"])
        note = db.create_annotation(item.id, author_user_id=1, body="Bring metrics", tags=["q4"])
        authored = db.list_annotations(item.id)
        assert [a.id for a in authored] == [note.id]
        overlays = db.list_tag_overlays_for_items([item.id], author_user_id=1)
        assert len(overlays[item.id]) == 1 and overlays[item.id][0].body == ""

        # Updating actor local tags updates the single empty-body overlay in place
        updated_overlay = db.set_actor_local_tags(
            item.id, author_user_id=1, tags=["focus", "urgent"]
        )
        assert updated_overlay.id == overlays[item.id][0].id
        assert updated_overlay.tags == ["focus", "urgent"]
        assert len(db.list_annotations(item.id, include_tag_overlays=True)) == 2

        link = db.create_link(item.id, target_type="note", target_id="n-1", label="Agenda")
        assert len(db.list_links(item.id)) == 1
        assert len(db.list_links_for_items([item.id])[item.id]) == 1
        assert db.delete_link(item.id, link.id) == 1
        assert db.list_links(item.id) == []

        assert db.soft_delete_item(item.id) is True
        with pytest.raises(CalendarItemNotFound):
            db.get_item(item.id)
    finally:
        db.close()


def test_base_exception_rolls_back_transaction(tmp_path):
    db = LocalCalendarDB(tmp_path / "rollback.db")
    try:
        with pytest.raises(KeyboardInterrupt):
            with db.transaction() as conn:
                conn.execute(
                    "INSERT INTO calendars (tenant_id, owner_user_id, name, timezone, visibility, created_at, updated_at) "
                    "VALUES ('local', 1, 'Aborted', 'UTC', 'private', '2026-12-08T00:00:00+00:00', '2026-12-08T00:00:00+00:00')"
                )
                raise KeyboardInterrupt()
        assert db.list_calendars() == []
    finally:
        db.close()


def test_recovery_adapter_validates_live_calendar_db(tmp_path):
    db_path = tmp_path / "tldw_chatbook_calendar.db"
    db = LocalCalendarDB(db_path)
    db.create_calendar(name="Personal", timezone="UTC")
    db.close()

    adapters = recovery_adapters()
    assert len(adapters) == 1
    assert adapters[0].owner_id == "calendar.local"
    assert adapters[0].validate(db_path) == ()


def test_missing_calendar_raises_not_found(tmp_path):
    db = LocalCalendarDB(tmp_path / "missing.db")
    try:
        with pytest.raises(CalendarNotFound):
            db.get_calendar(9999)
    finally:
        db.close()


def test_memberships_update_window_queries_and_memory_mode():
    db = LocalCalendarDB(Path(":memory:"))
    try:
        cal = db.create_calendar(name="Work", timezone="America/Los_Angeles")
        m1 = db.upsert_membership(cal.id, "user", "42", "viewer")
        m2 = db.upsert_membership(cal.id, "user", "42", "editor")
        assert m1.id == m2.id
        assert [m.role for m in db.list_memberships(cal.id)] == ["editor"]
        assert db.delete_membership(cal.id, "user", "42") == 1
        assert db.list_memberships(cal.id) == []

        offset_item = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Late PST Event",
            start_at="2026-12-07T23:00:00-08:00",
            end_at="2026-12-07T23:30:00-08:00",
            timezone="America/Los_Angeles",
        )
        past_recurring = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Old Daily",
            start_at="2020-01-01T09:00:00+00:00",
            end_at="2020-01-01T09:30:00+00:00",
        )
        db.upsert_recurrence(past_recurring.id, rrule="FREQ=DAILY")
        tombstone = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Remote Deleted",
            start_at="2026-12-08T12:00:00+00:00",
            source_owner="provider",
            provider_owned=True,
            remote_deleted_at="2026-12-08T11:00:00+00:00",
        )

        items = db.list_items_in_window(
            [cal.id],
            "2026-12-08T00:00:00+00:00",
            "2026-12-09T00:00:00+00:00",
        )
        assert {i.id for i in items} == {offset_item.id, past_recurring.id}

        with_tombstones = db.list_items_in_window(
            [cal.id],
            "2026-12-08T00:00:00+00:00",
            "2026-12-09T00:00:00+00:00",
            include_provider_tombstones=True,
        )
        assert {i.id for i in with_tombstones} == {
            offset_item.id,
            past_recurring.id,
            tombstone.id,
        }

        updated = db.update_item(offset_item.id, {"title": "Updated PST Event"})
        assert updated.title == "Updated PST Event"
        with pytest.raises(CalendarValidationError):
            db.update_item(offset_item.id, {"unknown_column": "nope"})
        with pytest.raises(CalendarValidationError):
            db.update_item(offset_item.id, {"status": None})
        with pytest.raises(CalendarValidationError):
            db.update_item(offset_item.id, {"all_day": None})
        assert db.delete_recurrence(past_recurring.id) == 1
        assert db.list_recurrences_for_items([past_recurring.id]) == {}
    finally:
        db.close()


def test_list_items_in_window_includes_todo_with_start_before_window_and_due_in_window(tmp_path):
    db = LocalCalendarDB(tmp_path / "due_window.db")
    try:
        cal = db.create_calendar(name="Tasks", timezone="UTC")
        timed_due = db.create_item(
            calendar_id=cal.id,
            kind="todo",
            title="Timed todo due in window",
            start_at="2026-12-01T09:00:00+00:00",
            end_at=None,
            due_at="2026-12-08T17:00:00+00:00",
        )
        all_day_due = db.create_item(
            calendar_id=cal.id,
            kind="todo",
            title="All-day todo due in window",
            start_at="2026-12-01",
            end_at=None,
            due_at="2026-12-08",
            all_day=True,
        )
        outside_due = db.create_item(
            calendar_id=cal.id,
            kind="todo",
            title="Todo due after window",
            start_at="2026-12-01T09:00:00+00:00",
            end_at=None,
            due_at="2026-12-20T17:00:00+00:00",
        )

        items = db.list_items_in_window(
            [cal.id],
            "2026-12-08T00:00:00+00:00",
            "2026-12-09T00:00:00+00:00",
        )
        found_ids = {i.id for i in items}
        assert timed_due.id in found_ids
        assert all_day_due.id in found_ids
        assert outside_due.id not in found_ids
    finally:
        db.close()
