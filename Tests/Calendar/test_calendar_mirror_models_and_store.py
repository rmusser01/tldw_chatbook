"""Unit and persistence tests for Calendar Sync v2 mirror models, LocalCalendarDB query, and store."""

from __future__ import annotations

import json

import pytest

from tldw_chatbook.Calendar_Interop.calendar_mirror_models import (
    MIRROR_UUID_METADATA_KEY,
    CalendarMirrorConflict,
    CalendarMirrorJournal,
    CalendarMirrorJournalStep,
    CalendarMirrorOperation,
    CalendarMirrorPlan,
    CalendarMirrorScope,
    CalendarMirrorSkipped,
    canonical_calendar_digest,
    canonical_item_digest,
    canonical_overlay_digest,
)
from tldw_chatbook.Calendar_Interop.calendar_mirror_store import (
    BASELINES_CURSOR_COLLECTION,
    CONFLICT_DATASET_ID,
    DOMAIN,
    JOURNAL_CURSOR_COLLECTION,
    CalendarMirrorStore,
)
from tldw_chatbook.Calendar_Interop.errors import CalendarValidationError
from tldw_chatbook.Calendar_Interop.local_calendar_db import (
    SCHEMA_VERSION,
    LocalCalendarDB,
)
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository


# ---------------------------------------------------------------------------
# 1. Canonical item & calendar digests
# ---------------------------------------------------------------------------


def test_canonical_item_digest_normalizes_utc_and_ignores_volatile_fields():
    base = {
        "id": 10,
        "kind": "event",
        "title": "Design Review",
        "description": "Walk through mirror spec",
        "location": "Room 4",
        "start_at": "2026-12-21T15:00:00Z",
        "end_at": "2026-12-21T16:30:00Z",
        "due_at": None,
        "all_day": False,
        "status": "confirmed",
        "updated_at": "2026-12-21T10:00:00Z",
        "metadata": {MIRROR_UUID_METADATA_KEY: "uuid-local-1", "extra": "ignored"},
    }
    equivalent = {
        "id": 999,
        "kind": "event",
        "title": "Design Review",
        "description": "Walk through mirror spec",
        "location": "Room 4",
        "start_at": "2026-12-21T15:00:00+00:00",
        "end_at": "2026-12-21T08:30:00-08:00",
        "due_at": "",
        "all_day": 0,
        "status": "confirmed",
        "updated_at": "2026-12-22T23:59:59Z",
        "metadata": {MIRROR_UUID_METADATA_KEY: "uuid-remote-2"},
    }

    assert canonical_item_digest(base) == canonical_item_digest(equivalent)
    assert len(canonical_item_digest(base)) == 64


@pytest.mark.parametrize(
    ("field", "new_value"),
    [
        ("title", "Updated Design Review"),
        ("start_at", "2026-12-21T16:00:00Z"),
        ("end_at", "2026-12-21T17:00:00Z"),
        ("due_at", "2026-12-22T09:00:00Z"),
        ("status", "cancelled"),
        ("location", "Zoom"),
        ("description", "Changed body"),
        ("all_day", True),
        ("kind", "todo"),
    ],
)
def test_canonical_item_digest_changes_on_meaningful_field_edits(field, new_value):
    base = {
        "kind": "event",
        "title": "Design Review",
        "description": "Notes",
        "location": "Room 4",
        "start_at": "2026-12-21T15:00:00Z",
        "end_at": "2026-12-21T16:00:00Z",
        "due_at": None,
        "all_day": False,
        "status": "confirmed",
    }
    mutated = dict(base)
    mutated[field] = new_value

    assert canonical_item_digest(base) != canonical_item_digest(mutated)


def test_canonical_calendar_digest_stability_and_sensitivity():
    cal_a = {
        "id": 1,
        "name": "Personal",
        "description": None,
        "color": "#336699",
        "timezone": "UTC",
        "visibility": "private",
        "updated_at": "2026-12-21T00:00:00Z",
    }
    cal_b = {
        "id": 42,
        "name": "Personal",
        "description": "",
        "color": "#336699",
        "timezone": "UTC",
        "visibility": "private",
        "updated_at": "2026-12-25T12:00:00Z",
    }
    cal_c = dict(cal_a, name="Work")

    assert canonical_calendar_digest(cal_a) == canonical_calendar_digest(cal_b)
    assert canonical_calendar_digest(cal_a) != canonical_calendar_digest(cal_c)


# ---------------------------------------------------------------------------
# 2. Canonical overlay digest
# ---------------------------------------------------------------------------


def test_canonical_overlay_digest_is_order_independent_and_ignores_empty_body_overlays():
    digest_a = canonical_overlay_digest(
        local_tags=["urgent", "team", "  team  "],
        links=[
            {"target_type": "note", "target_id": "n-2", "label": "Spec", "url": None},
            {"target_type": "url", "target_id": "u-1", "label": "Docs", "url": "https://example.test"},
        ],
        annotations=[
            {"body": "", "tags": ["actor-only-overlay"]},
            {"body": "   \t\n ", "tags": ["whitespace-overlay"]},
            {"body": "Bring metrics", "tags": ["q4", "review"]},
            {"body": "Check budget", "tags": ["finance"]},
        ],
    )
    digest_b = canonical_overlay_digest(
        local_tags=["team", "urgent"],
        links=[
            {"target_type": "url", "target_id": "u-1", "label": "Docs", "url": "https://example.test"},
            {"target_type": "note", "target_id": "n-2", "label": "Spec", "url": ""},
        ],
        annotations=[
            {"body": "  Check budget  ", "tags": ["finance"]},
            {"body": "Bring metrics", "tags": ["review", "q4"]},
        ],
    )

    assert digest_a == digest_b

    # Adding/removing real tag, link, or annotation changes digest
    assert digest_a != canonical_overlay_digest(
        local_tags=["team"],
        links=[
            {"target_type": "url", "target_id": "u-1", "label": "Docs", "url": "https://example.test"},
            {"target_type": "note", "target_id": "n-2", "label": "Spec", "url": ""},
        ],
        annotations=[
            {"body": "Check budget", "tags": ["finance"]},
            {"body": "Bring metrics", "tags": ["q4", "review"]},
        ],
    )
    assert digest_a != canonical_overlay_digest(
        local_tags=["team", "urgent"],
        links=[
            {"target_type": "url", "target_id": "u-1", "label": "Docs", "url": "https://example.test"},
        ],
        annotations=[
            {"body": "Check budget", "tags": ["finance"]},
            {"body": "Bring metrics", "tags": ["q4", "review"]},
        ],
    )
    assert digest_a != canonical_overlay_digest(
        local_tags=["team", "urgent"],
        links=[
            {"target_type": "url", "target_id": "u-1", "label": "Docs", "url": "https://example.test"},
            {"target_type": "note", "target_id": "n-2", "label": "Spec", "url": ""},
        ],
        annotations=[
            {"body": "Check budget", "tags": ["finance"]},
            {"body": "Bring metrics", "tags": ["q4", "review"]},
            {"body": "New action item", "tags": []},
        ],
    )


# ---------------------------------------------------------------------------
# 3. Journal serialization round-trip
# ---------------------------------------------------------------------------


def test_calendar_mirror_journal_to_dict_from_dict_round_trip():
    scope = CalendarMirrorScope(
        server_profile_id="prod-server",
        authenticated_principal_id="user-42",
        workspace_scope="ws-alpha",
    )
    journal = CalendarMirrorJournal(
        run_id="run-001",
        scope=scope,
        window_start="2026-11-21T00:00:00Z",
        window_end="2027-11-21T00:00:00Z",
        status="running",
        started_at="2026-12-21T12:00:00.000Z",
        updated_at="2026-12-21T12:01:00.000Z",
        steps=(
            CalendarMirrorJournalStep(
                step_id="step-1",
                op_kind="push_calendar_create",
                entity_type="calendar",
                status="done",
                local_id=3,
                remote_id=30,
                local_calendar_id=3,
                remote_calendar_id=30,
                title="Personal",
                summary="Create remote calendar Personal",
                correlation_uuid=None,
                conflict_key=None,
                payload={"name": "Personal", "timezone": "UTC"},
            ),
            CalendarMirrorJournalStep(
                step_id="step-2",
                op_kind="push_item_create",
                entity_type="item",
                status="in_progress",
                local_id=7,
                remote_id=None,
                local_calendar_id=3,
                remote_calendar_id=30,
                title="Kickoff",
                summary="Create remote item Kickoff",
                correlation_uuid="corr-uuid-999",
                conflict_key="item:7:70",
                resolution="keep-local",
                payload={
                    "title": "Kickoff",
                    "local_tags": ["focus"],
                    "metadata": {MIRROR_UUID_METADATA_KEY: "corr-uuid-999", "custom": 1},
                },
                error=None,
            ),
        ),
    )

    serialized = json.loads(json.dumps(journal.to_dict()))
    restored = CalendarMirrorJournal.from_dict(serialized)

    assert restored == journal
    assert restored.steps[1].correlation_uuid == "corr-uuid-999"
    assert restored.steps[1].conflict_key == "item:7:70"
    assert restored.steps[1].payload["metadata"][MIRROR_UUID_METADATA_KEY] == "corr-uuid-999"


def test_plan_and_scope_validation():
    with pytest.raises(ValueError, match="server_profile_id"):
        CalendarMirrorScope(server_profile_id="   ")

    scope = CalendarMirrorScope(server_profile_id="default")
    op = CalendarMirrorOperation(
        op_id="op-1",
        op_kind="push_item_create",
        entity_type="item",
        local_id=1,
        remote_id=None,
        local_calendar_id=1,
        remote_calendar_id=None,
        title="Standup",
        summary="Push Standup",
        correlation_uuid="u-1",
        payload={"title": "Standup"},
    )
    skipped = CalendarMirrorSkipped(
        entity_type="item",
        side="local",
        entity_id="99",
        title="External CalDAV",
        reason="provider_owned",
    )
    plan = CalendarMirrorPlan(
        plan_id="plan-1",
        scope=scope,
        window_start="2026-12-01T00:00:00Z",
        window_end="2027-01-01T00:00:00Z",
        remote_partial=False,
        operations=(op,),
        conflicts=(),
        skipped=(skipped,),
        warnings=(),
        has_pending_journal=False,
    )
    assert plan.operations == (op,)
    assert plan.skipped == (skipped,)


# ---------------------------------------------------------------------------
# 4. LocalCalendarDB.list_items_for_mirror
# ---------------------------------------------------------------------------


def test_local_calendar_db_list_items_for_mirror(tmp_path):
    db = LocalCalendarDB(tmp_path / "calendar.db")
    try:
        assert SCHEMA_VERSION == 2
        cal = db.create_calendar(name="Main", timezone="UTC")

        in_window = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="In Window",
            start_at="2026-12-15T10:00:00Z",
            end_at="2026-12-15T11:00:00Z",
        )
        soft_deleted_mapped = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Deleted Mapped",
            start_at="2026-12-16T10:00:00Z",
            end_at="2026-12-16T11:00:00Z",
        )
        assert db.soft_delete_item(soft_deleted_mapped.id) is True

        soft_deleted_unmapped = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Deleted Unmapped",
            start_at="2026-12-16T12:00:00Z",
            end_at="2026-12-16T13:00:00Z",
        )
        assert db.soft_delete_item(soft_deleted_unmapped.id) is True

        out_of_window_mapped = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Out Of Window Mapped",
            start_at="2025-01-10T10:00:00Z",
            end_at="2025-01-10T11:00:00Z",
        )
        out_of_window_unmapped = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Out Of Window Unmapped",
            start_at="2025-01-11T10:00:00Z",
            end_at="2025-01-11T11:00:00Z",
        )

        rows = db.list_items_for_mirror(
            "2026-12-01T00:00:00Z",
            "2026-12-31T00:00:00Z",
            include_item_ids=[
                in_window.id,
                in_window.id,  # duplicate id must not duplicate rows
                soft_deleted_mapped.id,
                out_of_window_mapped.id,
                999999,  # non-existent id safely ignored
            ],
        )

        returned_ids = [row.id for row in rows]
        assert len(returned_ids) == len(set(returned_ids))
        assert set(returned_ids) == {
            in_window.id,
            soft_deleted_mapped.id,
            out_of_window_mapped.id,
        }
        assert soft_deleted_unmapped.id not in returned_ids
        assert out_of_window_unmapped.id not in returned_ids

        deleted_row = next(r for r in rows if r.id == soft_deleted_mapped.id)
        assert deleted_row.deleted_at is not None

        with pytest.raises(CalendarValidationError):
            db.list_items_for_mirror("2026-12-31T00:00:00Z", "2026-12-01T00:00:00Z")

        # Verify schema version untouched
        with db.connection() as conn:
            meta = conn.execute(
                "SELECT value FROM local_calendar_schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            assert meta["value"] == str(SCHEMA_VERSION)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 5. CalendarMirrorStore over real in-memory SyncStateRepository
# ---------------------------------------------------------------------------


def test_store_bind_identity_once_prevents_duplicate_conflict_reports():
    repo = SyncStateRepository(":memory:")
    try:
        store = CalendarMirrorStore(repo)
        scope = CalendarMirrorScope(
            server_profile_id="srv-1",
            authenticated_principal_id="principal-1",
            workspace_scope="ws-1",
        )

        assert store.bind_identity_once(scope, "calendar", 1, 10) is True
        # Repeating the exact same binding is a clean no-op
        assert store.bind_identity_once(scope, "calendar", 1, 10) is False
        # Re-binding an already-bound local_id or remote_id does NOT trigger conflict inserts
        assert store.bind_identity_once(scope, "calendar", 1, 20) is False
        assert store.bind_identity_once(scope, "calendar", 2, 10) is False

        assert repo.list_conflict_reports(domain=DOMAIN) == []

        local_to_remote, remote_to_local = store.load_identity_maps(scope)
        assert local_to_remote["calendar"] == {1: 10}
        assert remote_to_local["calendar"] == {10: 1}
    finally:
        repo.close()


def test_store_load_identity_maps_applies_superseded_baseline_ids_without_dead_ids():
    repo = SyncStateRepository(":memory:")
    try:
        store = CalendarMirrorStore(repo)
        scope = CalendarMirrorScope(
            server_profile_id="srv-1",
            authenticated_principal_id="principal-1",
            workspace_scope=None,
        )

        # Initial append-once bindings
        assert store.bind_identity_once(scope, "item", 1, 100) is True
        assert store.bind_identity_once(scope, "item", 2, 200) is True

        # Case A: remote 100 was deleted & local 1 re-created on remote as 101 (keep-local)
        # Case B: local 2 was deleted & remote 200 restored locally as 22 (accept-remote)
        store.save_baselines(
            scope,
            {
                "item:1": {
                    "entity_type": "item",
                    "local_id": 1,
                    "remote_id": 101,
                    "item_digest": "d-1",
                    "overlay_digest": "o-1",
                },
                "item:22": {
                    "entity_type": "item",
                    "local_id": 22,
                    "remote_id": 200,
                    "item_digest": "d-22",
                    "overlay_digest": "o-22",
                },
            },
        )

        local_to_remote, remote_to_local = store.load_identity_maps(scope)
        assert local_to_remote["item"] == {1: 101, 22: 200}
        assert remote_to_local["item"] == {101: 1, 200: 22}
        # Dead IDs 100 (old remote) and 2 (old local) must not linger
        assert 100 not in remote_to_local["item"]
        assert 2 not in local_to_remote["item"]
    finally:
        repo.close()


def test_store_isolates_scopes_with_none_vs_non_none_principal():
    repo = SyncStateRepository(":memory:")
    try:
        store = CalendarMirrorStore(repo)
        scope_anon = CalendarMirrorScope(
            server_profile_id="srv-1",
            authenticated_principal_id=None,
            workspace_scope=None,
        )
        scope_user = CalendarMirrorScope(
            server_profile_id="srv-1",
            authenticated_principal_id="user-7",
            workspace_scope=None,
        )

        assert store.bind_identity_once(scope_anon, "item", 1, 10) is True
        assert store.bind_identity_once(scope_user, "item", 1, 99) is True

        l2r_anon, r2l_anon = store.load_identity_maps(scope_anon)
        l2r_user, r2l_user = store.load_identity_maps(scope_user)

        assert l2r_anon["item"] == {1: 10}
        assert r2l_anon["item"] == {10: 1}
        assert l2r_user["item"] == {1: 99}
        assert r2l_user["item"] == {99: 1}
        assert repo.list_conflict_reports(domain=DOMAIN) == []
    finally:
        repo.close()


def test_store_baselines_and_journal_round_trip_via_remote_pull_cursors():
    repo = SyncStateRepository(":memory:")
    try:
        store = CalendarMirrorStore(repo)
        scope = CalendarMirrorScope(
            server_profile_id="srv-1",
            authenticated_principal_id="u-1",
            workspace_scope="ws-1",
        )

        assert store.load_baselines(scope) == {}
        assert store.load_journal(scope) is None

        baselines = {
            "calendar:1": {
                "entity_type": "calendar",
                "local_id": 1,
                "remote_id": 10,
                "calendar_digest": "cal-hash",
            },
            "item:5": {
                "entity_type": "item",
                "local_id": 5,
                "remote_id": 50,
                "item_digest": "item-hash",
                "overlay_digest": "overlay-hash",
                "anchor_start": "2026-12-21T10:00:00Z",
                "recurring_push_only": False,
            },
        }
        store.save_baselines(scope, baselines)
        assert store.load_baselines(scope) == baselines

        # Confirm stored in remote_pull_cursors under expected collection
        raw_baselines_cursor = repo.get_remote_pull_cursor(
            source_authority="server",
            server_profile_id="srv-1",
            authenticated_principal_id="u-1",
            workspace_scope="ws-1",
            domain=DOMAIN,
            remote_collection=BASELINES_CURSOR_COLLECTION,
        )
        assert raw_baselines_cursor.cursor is not None

        journal = CalendarMirrorJournal(
            run_id="run-42",
            scope=scope,
            window_start="2026-11-21T00:00:00Z",
            window_end="2027-11-21T00:00:00Z",
            status="running",
            started_at="2026-12-21T10:00:00.000Z",
            updated_at="2026-12-21T10:00:01.000Z",
            steps=(
                CalendarMirrorJournalStep(
                    step_id="s-1",
                    op_kind="pull_item_create",
                    entity_type="item",
                    status="pending",
                    remote_id=50,
                    title="Remote Event",
                    summary="Pull Remote Event",
                    correlation_uuid="corr-50",
                    payload={"title": "Remote Event"},
                ),
            ),
        )
        store.save_journal(scope, journal)
        assert store.load_journal(scope) == journal

        raw_journal_cursor = repo.get_remote_pull_cursor(
            source_authority="server",
            server_profile_id="srv-1",
            authenticated_principal_id="u-1",
            workspace_scope="ws-1",
            domain=DOMAIN,
            remote_collection=JOURNAL_CURSOR_COLLECTION,
        )
        assert raw_journal_cursor.cursor is not None

        store.save_journal(scope, None)
        assert store.load_journal(scope) is None
    finally:
        repo.close()


def test_store_conflicts_and_reports_persist_cleanly():
    repo = SyncStateRepository(":memory:")
    try:
        store = CalendarMirrorStore(repo)
        scope = CalendarMirrorScope(
            server_profile_id="srv-1",
            authenticated_principal_id="u-1",
            workspace_scope="ws-1",
        )

        conflict = CalendarMirrorConflict(
            conflict_key="item:1:10",
            kind="both_modified",
            entity_type="item",
            local_id=1,
            remote_id=10,
            item_label="Roadmap Sync",
            cause="Both local and server copies changed since the last sync baseline.",
            local_summary="Local: Roadmap Sync (2026-12-21T10:00:00Z)",
            remote_summary="Server: Roadmap Sync v2 (2026-12-21T11:00:00Z)",
            local_digest="local-d",
            remote_digest="remote-d",
            baseline_digest="base-d",
        )

        stored = store.record_conflict(scope, conflict, resolution_status="open")
        assert stored["resolution_status"] == "open"
        assert stored["dataset_id"] == CONFLICT_DATASET_ID
        assert stored["domain"] == DOMAIN

        open_rows = store.list_open_conflicts(scope)
        assert len(open_rows) == 1
        assert open_rows[0]["source_conflict_key"] == "item:1:10"

        for next_status in ("defer-later", "keep-local", "accept-remote", "duplicate-fork"):
            updated = store.record_conflict(scope, conflict, resolution_status=next_status)
            assert updated["resolution_status"] == next_status
            assert store.list_open_conflicts(scope) == []

        # Mirror report persistence (dry_run=True and dry_run=False)
        dry_report = store.record_report(
            scope,
            dry_run=True,
            payload={"plan_id": "plan-1", "operations": 2, "conflicts": 1},
        )
        apply_report = store.record_report(
            scope,
            dry_run=False,
            payload={"run_id": "run-1", "applied_count": 2},
        )
        assert dry_report["dry_run"] is True
        assert dry_report["write_enabled"] is False
        assert apply_report["dry_run"] is False
        assert apply_report["write_enabled"] is True

        reports = repo.list_mirror_reports(domain=DOMAIN)
        assert len(reports) == 2
        assert reports[0]["report"]["plan_id"] == "plan-1"
        assert reports[1]["report"]["run_id"] == "run-1"
    finally:
        repo.close()


def test_store_load_identity_maps_preserves_tombstoned_superseded_pair_and_prefers_active_replacement():
    repo = SyncStateRepository(":memory:")
    try:
        store = CalendarMirrorStore(repo)
        scope = CalendarMirrorScope(
            server_profile_id="srv-1",
            authenticated_principal_id="u-1",
            workspace_scope=None,
        )

        # Initial immutable bindings: (1, 100) and (2, 200)
        assert store.bind_identity_once(scope, "item", 1, 100) is True
        assert store.bind_identity_once(scope, "item", 2, 200) is True

        # (a) Local 1 was previously superseded to remote 101, then later marked deleted=True.
        #     Dead remote 100 must NOT resurrect and latest tombstoned remote 101 must remain bound.
        # (b) Tombstoned (2, 200) coexists with an active replacement (22, 200) listed BEFORE it;
        #     the active replacement must cleanly win and evict tombstoned local 2.
        store.save_baselines(
            scope,
            {
                "item:22": {
                    "entity_type": "item",
                    "local_id": 22,
                    "remote_id": 200,
                    "deleted": False,
                    "item_digest": "d-22",
                },
                "item:2": {
                    "entity_type": "item",
                    "local_id": 2,
                    "remote_id": 200,
                    "deleted": True,
                    "item_digest": "d-2",
                },
                "item:1": {
                    "entity_type": "item",
                    "local_id": 1,
                    "remote_id": 101,
                    "deleted": True,
                    "item_digest": "d-1",
                },
            },
        )

        local_to_remote, remote_to_local = store.load_identity_maps(scope)
        assert local_to_remote["item"] == {1: 101, 22: 200}
        assert remote_to_local["item"] == {101: 1, 200: 22}
        assert 100 not in remote_to_local["item"]
        assert 2 not in local_to_remote["item"]
    finally:
        repo.close()


def test_scope_normalizes_blank_optional_fields_to_none():
    blank_scope = CalendarMirrorScope(
        server_profile_id="srv-1",
        authenticated_principal_id="",
        workspace_scope="   ",
    )
    none_scope = CalendarMirrorScope(
        server_profile_id="srv-1",
        authenticated_principal_id=None,
        workspace_scope=None,
    )

    assert blank_scope.authenticated_principal_id is None
    assert blank_scope.workspace_scope is None
    assert blank_scope == none_scope


def test_canonical_overlay_digest_ignores_none_entries_in_tags():
    with_nones = canonical_overlay_digest(
        local_tags=["team", None, "  "],  # type: ignore[list-item]
        links=[],
        annotations=[{"body": "Check notes", "tags": ["q4", None, ""]}],
    )
    clean = canonical_overlay_digest(
        local_tags=["team"],
        links=[],
        annotations=[{"body": "Check notes", "tags": ["q4"]}],
    )
    literal_none = canonical_overlay_digest(
        local_tags=["team", "None"],
        links=[],
        annotations=[{"body": "Check notes", "tags": ["q4", "None"]}],
    )

    assert with_nones == clean
    assert with_nones != literal_none


def test_store_record_report_forces_write_enabled_false_on_dry_run():
    repo = SyncStateRepository(":memory:")
    try:
        store = CalendarMirrorStore(repo)
        scope = CalendarMirrorScope(server_profile_id="srv-1")

        dry = store.record_report(
            scope,
            dry_run=True,
            payload={"plan_id": "p-1", "write_enabled": True},
        )
        assert dry["dry_run"] is True
        assert dry["write_enabled"] is False
        assert dry["report"]["write_enabled"] is False

        applied_false = store.record_report(
            scope,
            dry_run=False,
            payload={"run_id": "r-1", "write_enabled": False},
        )
        assert applied_false["dry_run"] is False
        assert applied_false["write_enabled"] is False
    finally:
        repo.close()
