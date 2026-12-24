"""Comprehensive unit & integration tests for CalendarMirrorService and lazy app wiring."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_chatbook.Calendar_Interop.calendar_mirror_models import (
    MIRROR_UUID_METADATA_KEY,
    CalendarMirrorScope,
)
from tldw_chatbook.Calendar_Interop.calendar_mirror_service import CalendarMirrorService
from tldw_chatbook.Calendar_Interop.calendar_mirror_store import CalendarMirrorStore
from tldw_chatbook.Calendar_Interop.constants import (
    CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
    CALENDAR_SOURCE_OWNER_PROVIDER,
    LOCAL_OWNER_USER_ID,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarSyncError,
    CalendarValidationError,
)
from tldw_chatbook.Calendar_Interop.local_calendar_db import LocalCalendarDB
from tldw_chatbook.Calendar_Interop.local_calendar_service import (
    LocalCalendarService,
    _annotation_row_to_response,
    _calendar_row_to_response,
    _link_row_to_response,
)
from tldw_chatbook.Calendar_Interop.server_calendar_service import CALENDAR_OPERATION_SPECS
from tldw_chatbook.Calendar_Interop.view_service import (
    CalendarViewFilters,
    CalendarViewService,
)
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.runtime_policy.enforcement import ServicePolicyEnforcer
from tldw_chatbook.runtime_policy.types import PolicyDeniedError, RuntimeSourceState
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationCreateRequest,
    CalendarAnnotationListResponse,
    CalendarAnnotationResponse,
    CalendarCreateRequest,
    CalendarItemCreateRequest,
    CalendarItemDeleteResponse,
    CalendarItemResponse,
    CalendarItemUpdateRequest,
    CalendarLinkCreateRequest,
    CalendarLinkDeleteResponse,
    CalendarLinkListResponse,
    CalendarLinkResponse,
    CalendarListResponse,
    CalendarLocalTagsUpdateRequest,
    CalendarResponse,
    CalendarViewItemResponse,
    CalendarViewResponse,
)

FIXED_NOW = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)


class FakeServerCalendarService:
    """In-memory PR #3019 server double backed by a second ``LocalCalendarDB``.

    Intentionally omits ``get_item``, returns ``CalendarViewItemResponse`` from
    ``get_agenda`` (no ``updated_at`` / ``timezone`` / raw ``recurrence``),
    validates payloads with PR #3019 Pydantic models, enforces server policy
    actions when wired, and exposes deterministic fault-injection hooks.
    """

    def __init__(
        self,
        *,
        policy_enforcer: Any | None = None,
        author_user_id: int = LOCAL_OWNER_USER_ID,
    ) -> None:
        self.db = LocalCalendarDB(":memory:")
        self.policy_enforcer = policy_enforcer
        self.author_user_id = author_user_id
        self.partial_override: bool = False
        self.extra_projections: list[CalendarViewItemResponse] = []
        self.before_create_item: Callable[[CalendarItemCreateRequest], None] | None = None
        self.after_create_item: Callable[[CalendarItemResponse], None] | None = None
        self.before_update_item: Callable[[int, CalendarItemUpdateRequest], None] | None = None
        self.before_delete_item: Callable[[int], None] | None = None
        self.before_create_calendar: Callable[[CalendarCreateRequest], None] | None = None
        self.create_item_calls: int = 0
        self.update_item_calls: int = 0
        self.delete_item_calls: int = 0

    def close(self) -> None:
        self.db.close()

    def _enforce(self, op_name: str) -> None:
        if self.policy_enforcer is None:
            return
        action_id = CALENDAR_OPERATION_SPECS[op_name].action_id
        self.policy_enforcer.require_allowed(action_id=action_id)

    async def list_calendars(self, *, include_archived: bool = False) -> CalendarListResponse:
        self._enforce("list_calendars")
        rows = self.db.list_calendars(include_archived=include_archived)
        items = [_calendar_row_to_response(row) for row in rows]
        return CalendarListResponse(items=items, total=len(items))

    async def create_calendar(
        self, payload: CalendarCreateRequest | Mapping[str, Any]
    ) -> CalendarResponse:
        self._enforce("create_calendar")
        req = (
            payload
            if isinstance(payload, CalendarCreateRequest)
            else CalendarCreateRequest.model_validate(dict(payload))
        )
        if self.before_create_calendar is not None:
            self.before_create_calendar(req)
        row = self.db.create_calendar(
            name=req.name,
            description=req.description,
            color=req.color,
            timezone=req.timezone,
            org_id=req.org_id,
            visibility=req.visibility,
            default_reminder_policy=req.default_reminder_policy,
            rbac_policy_ref=req.rbac_policy_ref,
        )
        return _calendar_row_to_response(row)

    async def get_agenda(
        self,
        start_at: str,
        end_at: str,
        calendar_ids: list[int] | None = None,
        include_scheduled_tasks: bool = True,
    ) -> CalendarViewResponse:
        self._enforce("get_agenda")
        view = CalendarViewService(
            db=self.db,
            scheduled_tasks_loader=(
                (lambda _s, _e: (list(self.extra_projections), []))
                if include_scheduled_tasks or self.extra_projections
                else None
            ),
            author_user_id=self.author_user_id,
        )
        resp = await view.agenda(
            start_at,
            end_at,
            filters=CalendarViewFilters(
                calendar_ids=calendar_ids,
                include_scheduled_tasks=bool(include_scheduled_tasks or self.extra_projections),
            ),
        )
        if self.partial_override:
            return resp.model_copy(
                update={
                    "partial": True,
                    "warnings": [*resp.warnings, "Server occurrence limit reached (partial)"],
                }
            )
        return resp

    async def create_item(
        self, payload: CalendarItemCreateRequest | Mapping[str, Any]
    ) -> CalendarItemResponse:
        self._enforce("create_item")
        req = (
            payload
            if isinstance(payload, CalendarItemCreateRequest)
            else CalendarItemCreateRequest.model_validate(dict(payload))
        )
        if self.before_create_item is not None:
            self.before_create_item(req)
        self.create_item_calls += 1
        rec_payload = req.recurrence.model_dump() if req.recurrence is not None else None
        row = self.db.create_item(
            calendar_id=req.calendar_id,
            kind=req.kind,
            title=req.title,
            description=req.description,
            location=req.location,
            start_at=req.start_at,
            end_at=req.end_at,
            due_at=req.due_at,
            timezone=req.timezone,
            all_day=req.all_day,
            status=req.status,
            local_tags=req.local_tags,
            metadata=req.metadata,
            recurrence=rec_payload,
        )
        resp = CalendarItemResponse(
            id=row.id,
            calendar_id=row.calendar_id,
            kind=row.kind,
            source_owner=row.source_owner,
            provider_owned=row.provider_owned,
            title=row.title,
            description=row.description,
            location=row.location,
            start_at=row.start_at,
            end_at=row.end_at,
            due_at=row.due_at,
            timezone=row.timezone,
            all_day=row.all_day,
            status=row.status,
            local_tags=list(row.local_tags),
            metadata=dict(row.metadata),
            created_at=row.created_at,
            updated_at=row.updated_at,
        )
        if self.after_create_item is not None:
            self.after_create_item(resp)
        return resp

    async def update_item(
        self, item_id: int, payload: CalendarItemUpdateRequest | Mapping[str, Any]
    ) -> CalendarItemResponse:
        self._enforce("update_item")
        req = (
            payload
            if isinstance(payload, CalendarItemUpdateRequest)
            else CalendarItemUpdateRequest.model_validate(dict(payload))
        )
        if self.before_update_item is not None:
            self.before_update_item(item_id, req)
        self.update_item_calls += 1
        updates = req.model_dump(exclude_unset=True, exclude={"recurrence"})
        row = self.db.update_item(item_id, updates)
        return CalendarItemResponse(
            id=row.id,
            calendar_id=row.calendar_id,
            kind=row.kind,
            source_owner=row.source_owner,
            provider_owned=row.provider_owned,
            title=row.title,
            description=row.description,
            location=row.location,
            start_at=row.start_at,
            end_at=row.end_at,
            due_at=row.due_at,
            timezone=row.timezone,
            all_day=row.all_day,
            status=row.status,
            local_tags=list(row.local_tags),
            metadata=dict(row.metadata),
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def delete_item(self, item_id: int) -> CalendarItemDeleteResponse:
        self._enforce("delete_item")
        if self.before_delete_item is not None:
            self.before_delete_item(item_id)
        self.delete_item_calls += 1
        # Raise CalendarItemNotFound if missing/already deleted, matching server 404.
        self.db.get_item(item_id)
        deleted = self.db.soft_delete_item(item_id)
        return CalendarItemDeleteResponse(deleted=deleted)

    async def update_local_tags(
        self, item_id: int, payload: CalendarLocalTagsUpdateRequest | Mapping[str, Any]
    ) -> CalendarItemResponse:
        self._enforce("update_local_tags")
        req = (
            payload
            if isinstance(payload, CalendarLocalTagsUpdateRequest)
            else CalendarLocalTagsUpdateRequest.model_validate(dict(payload))
        )
        with self.db.transaction() as conn:
            self.db.set_actor_local_tags_in_tx(conn, item_id, self.author_user_id, req.tags)
            row = self.db.update_item_in_tx(conn, item_id, {"local_tags": list(req.tags)})
        return CalendarItemResponse(
            id=row.id,
            calendar_id=row.calendar_id,
            kind=row.kind,
            source_owner=row.source_owner,
            provider_owned=row.provider_owned,
            title=row.title,
            description=row.description,
            location=row.location,
            start_at=row.start_at,
            end_at=row.end_at,
            due_at=row.due_at,
            timezone=row.timezone,
            all_day=row.all_day,
            status=row.status,
            local_tags=list(row.local_tags),
            metadata=dict(row.metadata),
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def list_annotations(self, item_id: int) -> CalendarAnnotationListResponse:
        self._enforce("list_annotations")
        # Include empty-body tag overlay rows here intentionally to prove
        # CalendarMirrorService filters them out defensively!
        rows = self.db.list_annotations(item_id, include_tag_overlays=True)
        items = [_annotation_row_to_response(row) for row in rows]
        return CalendarAnnotationListResponse(items=items, total=len(items))

    async def create_annotation(
        self, item_id: int, payload: CalendarAnnotationCreateRequest | Mapping[str, Any]
    ) -> CalendarAnnotationResponse:
        self._enforce("create_annotation")
        req = (
            payload
            if isinstance(payload, CalendarAnnotationCreateRequest)
            else CalendarAnnotationCreateRequest.model_validate(dict(payload))
        )
        if not req.body.strip():
            raise CalendarValidationError("422: Annotation body cannot be empty")
        row = self.db.create_annotation(
            item_id,
            author_user_id=self.author_user_id,
            body=req.body,
            tags=req.tags,
        )
        return _annotation_row_to_response(row)

    async def list_links(self, item_id: int) -> CalendarLinkListResponse:
        self._enforce("list_links")
        rows = self.db.list_links(item_id)
        items = [_link_row_to_response(row) for row in rows]
        return CalendarLinkListResponse(items=items, total=len(items))

    async def create_link(
        self, item_id: int, payload: CalendarLinkCreateRequest | Mapping[str, Any]
    ) -> CalendarLinkResponse:
        self._enforce("create_link")
        req = (
            payload
            if isinstance(payload, CalendarLinkCreateRequest)
            else CalendarLinkCreateRequest.model_validate(dict(payload))
        )
        row = self.db.create_link(
            item_id,
            target_type=req.target_type,
            target_id=req.target_id,
            label=req.label,
            url=req.url,
            metadata=req.metadata,
        )
        return _link_row_to_response(row)

    async def delete_link(self, item_id: int, link_id: int) -> CalendarLinkDeleteResponse:
        self._enforce("delete_link")
        removed = self.db.delete_link(item_id, link_id)
        return CalendarLinkDeleteResponse(removed=removed)


def _make_harness(
    *,
    policy_enforcer: Any | None = None,
    scope: CalendarMirrorScope | None = None,
) -> tuple[LocalCalendarService, FakeServerCalendarService, SyncStateRepository, CalendarMirrorService]:
    local_svc = LocalCalendarService(db_path=":memory:", policy_enforcer=policy_enforcer)
    server_svc = FakeServerCalendarService(policy_enforcer=policy_enforcer)
    sync_repo = SyncStateRepository(":memory:")
    effective_scope = scope or CalendarMirrorScope(
        server_profile_id="srv-test",
        authenticated_principal_id="user-1",
        workspace_scope="ws-main",
    )
    mirror = CalendarMirrorService(
        local_service=local_svc,
        server_service=server_svc,
        sync_state_repo=sync_repo,
        scope_provider=lambda: effective_scope,
        policy_enforcer=policy_enforcer,
    )
    return local_svc, server_svc, sync_repo, mirror


def _close_harness(
    local_svc: LocalCalendarService,
    server_svc: FakeServerCalendarService,
    sync_repo: SyncStateRepository,
) -> None:
    local_svc.close()
    server_svc.close()
    sync_repo.close()


# ---------------------------------------------------------------------------
# 1. Clean bidirectional sync + idempotency + metadata & overlay safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_bidirectional_sync_preserves_metadata_overlays_and_is_idempotent():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        # Local calendar + event + dated todo + overlays (including empty-body tag overlay)
        local_cal = local_svc.db.create_calendar(
            name="Local Work",
            description="Offline work",
            color="#3366ff",
            timezone="UTC",
        )
        local_event = local_svc.db.create_item(
            calendar_id=local_cal.id,
            kind="event",
            title="Design Review",
            description="Review v2 architecture",
            location="Room A",
            start_at="2026-12-22T14:00:00Z",
            end_at="2026-12-22T15:00:00Z",
            local_tags=["architecture", "q4"],
            metadata={"user_custom": "keep-me", "priority": 1},
        )
        local_svc.db.set_actor_local_tags(
            local_event.id, LOCAL_OWNER_USER_ID, ["architecture", "q4"]
        )
        local_svc.db.create_link(
            local_event.id,
            target_type="note",
            target_id="note-42",
            label="Design Doc",
            url="tldw://notes/42",
        )
        local_svc.db.create_annotation(
            local_event.id,
            LOCAL_OWNER_USER_ID,
            body="Bring sequence diagram",
            tags=["prep"],
        )
        local_svc.db.create_item(
            calendar_id=local_cal.id,
            kind="todo",
            title="Cut Release",
            due_at="2026-12-23T18:00:00Z",
            status="confirmed",
            metadata={"ticket": "TASK-47973"},
        )

        # Server calendar + event + overlays (including empty-body tag overlay)
        remote_cal = server_svc.db.create_calendar(
            name="Server Personal",
            description="Cloud calendar",
            color="#00aa88",
            timezone="UTC",
        )
        remote_event = server_svc.db.create_item(
            calendar_id=remote_cal.id,
            kind="event",
            title="Dentist",
            description="Annual checkup",
            location="Clinic",
            start_at="2026-12-24T09:00:00Z",
            end_at="2026-12-24T10:00:00Z",
            local_tags=["health"],
            metadata={"clinic_ref": "D-100"},
        )
        server_svc.db.set_actor_local_tags(remote_event.id, LOCAL_OWNER_USER_ID, ["health"])
        server_svc.db.create_link(
            remote_event.id,
            target_type="url",
            target_id="clinic-site",
            label="Clinic Portal",
            url="https://clinic.example.test",
        )
        server_svc.db.create_annotation(
            remote_event.id,
            LOCAL_OWNER_USER_ID,
            body="Arrive 10m early",
            tags=["reminder"],
        )

        plan = await mirror.preview(now=FIXED_NOW)
        assert plan.conflicts == ()
        assert plan.has_pending_journal is False
        op_kinds = [op.op_kind for op in plan.operations]
        assert "push_calendar_create" in op_kinds
        assert "pull_calendar_create" in op_kinds
        assert op_kinds.count("push_item_create") == 2
        assert op_kinds.count("pull_item_create") == 1

        result = await mirror.apply(plan)
        assert result.errors == ()
        assert result.applied_count == len(plan.operations)
        assert result.resumed is False
        assert mirror.pending_journal() is None

        # Verify server received local calendar + event + todo with preserved metadata & overlays
        srv_cals = {c.name: c for c in server_svc.db.list_calendars()}
        assert "Local Work" in srv_cals
        srv_items = {
            item.title: item
            for item in server_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
        }
        assert "Design Review" in srv_items
        assert "Cut Release" in srv_items
        pushed_ev = srv_items["Design Review"]
        assert pushed_ev.calendar_id == srv_cals["Local Work"].id
        assert pushed_ev.metadata["user_custom"] == "keep-me"
        assert pushed_ev.metadata["priority"] == 1
        assert pushed_ev.metadata.get(MIRROR_UUID_METADATA_KEY)
        assert set(pushed_ev.local_tags) == {"architecture", "q4"}
        pushed_links = server_svc.db.list_links(pushed_ev.id)
        assert len(pushed_links) == 1
        assert pushed_links[0].target_type == "note"
        assert pushed_links[0].target_id == "note-42"
        pushed_anns = server_svc.db.list_annotations(pushed_ev.id, include_tag_overlays=False)
        assert len(pushed_anns) == 1
        assert pushed_anns[0].body == "Bring sequence diagram"
        assert pushed_anns[0].tags == ["prep"]

        pushed_todo = srv_items["Cut Release"]
        assert pushed_todo.kind == "todo"
        assert pushed_todo.metadata["ticket"] == "TASK-47973"
        assert pushed_todo.metadata.get(MIRROR_UUID_METADATA_KEY)

        # Verify local received server calendar + event with preserved metadata & overlays
        loc_cals = {c.name: c for c in local_svc.db.list_calendars()}
        assert "Server Personal" in loc_cals
        loc_items = {
            item.title: item
            for item in local_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
        }
        assert "Dentist" in loc_items
        pulled_ev = loc_items["Dentist"]
        assert pulled_ev.calendar_id == loc_cals["Server Personal"].id
        assert pulled_ev.metadata["clinic_ref"] == "D-100"
        assert pulled_ev.metadata.get(MIRROR_UUID_METADATA_KEY)
        assert set(pulled_ev.local_tags) == {"health"}
        pulled_links = local_svc.db.list_links(pulled_ev.id)
        assert len(pulled_links) == 1
        assert pulled_links[0].target_id == "clinic-site"
        pulled_anns = local_svc.db.list_annotations(pulled_ev.id, include_tag_overlays=False)
        assert len(pulled_anns) == 1
        assert pulled_anns[0].body == "Arrive 10m early"

        # Second preview is completely idempotent (0 ops, 0 conflicts)
        plan2 = await mirror.preview(now=FIXED_NOW)
        assert plan2.operations == ()
        assert plan2.conflicts == ()
        assert plan2.warnings == ()

        # Verify mirror reports were recorded (dry-run + apply)
        reports = sync_repo.list_mirror_reports(domain="calendar")
        assert len(reports) >= 2
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


# ---------------------------------------------------------------------------
# 2. All 3 conflict classes x all 4 resolutions
# ---------------------------------------------------------------------------


async def _seed_synced_pair(
    local_svc: LocalCalendarService,
    server_svc: FakeServerCalendarService,
    mirror: CalendarMirrorService,
    *,
    title: str = "Shared Event",
) -> tuple[int, int]:
    cal = local_svc.db.create_calendar(name="Main", timezone="UTC")
    item = local_svc.db.create_item(
        calendar_id=cal.id,
        kind="event",
        title=title,
        description="Initial",
        start_at="2026-12-25T10:00:00Z",
        end_at="2026-12-25T11:00:00Z",
        local_tags=["base"],
        metadata={"origin": "seed"},
    )
    local_svc.db.create_link(item.id, target_type="note", target_id="n-1", label="Base Note")
    local_svc.db.create_annotation(item.id, LOCAL_OWNER_USER_ID, body="Base note", tags=["init"])

    plan = await mirror.preview(now=FIXED_NOW)
    await mirror.apply(plan)

    srv_items = server_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
    assert len(srv_items) == 1
    return item.id, srv_items[0].id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolution",
    ["keep-local", "accept-remote", "duplicate-fork", "defer-later"],
)
async def test_both_modified_conflict_all_resolutions(resolution: str):
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_id, remote_id = await _seed_synced_pair(local_svc, server_svc, mirror)

        # Divergent edits on both sides
        local_svc.db.update_item(
            local_id, {"title": "Local Title", "description": "Local desc", "local_tags": ["loc"]}
        )
        local_svc.db.set_actor_local_tags(local_id, LOCAL_OWNER_USER_ID, ["loc"])
        server_svc.db.update_item(
            remote_id, {"title": "Remote Title", "description": "Remote desc", "local_tags": ["rem"]}
        )
        server_svc.db.set_actor_local_tags(remote_id, LOCAL_OWNER_USER_ID, ["rem"])

        plan = await mirror.preview(now=FIXED_NOW)
        assert len(plan.conflicts) == 1
        conflict = plan.conflicts[0]
        assert conflict.kind == "both_modified"
        assert len(mirror.list_open_conflicts()) == 1

        res = await mirror.apply(plan, {conflict.conflict_key: resolution})
        assert res.errors == ()

        if resolution == "keep-local":
            assert res.resolved_conflicts == 1
            assert server_svc.db.get_item(remote_id).title == "Local Title"
            assert set(server_svc.db.get_item(remote_id).local_tags) == {"loc"}
            assert mirror.list_open_conflicts() == []
            next_plan = await mirror.preview(now=FIXED_NOW)
            assert next_plan.operations == ()
            assert next_plan.conflicts == ()
        elif resolution == "accept-remote":
            assert res.resolved_conflicts == 1
            assert local_svc.db.get_item(local_id).title == "Remote Title"
            assert set(local_svc.db.get_item(local_id).local_tags) == {"rem"}
            assert mirror.list_open_conflicts() == []
            next_plan = await mirror.preview(now=FIXED_NOW)
            assert next_plan.operations == ()
            assert next_plan.conflicts == ()
        elif resolution == "duplicate-fork":
            assert res.resolved_conflicts == 1
            assert mirror.list_open_conflicts() == []
            # Mapped local item now matches remote
            assert local_svc.db.get_item(local_id).title == "Remote Title"
            # Unmapped "(Local copy)" created with local content
            all_local = local_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
            copies = [i for i in all_local if i.title == "Local Title (Local copy)"]
            assert len(copies) == 1
            assert copies[0].id != local_id
            assert copies[0].description == "Local desc"
            store = CalendarMirrorStore(sync_repo)
            l2r, _ = store.load_identity_maps(plan.scope)
            assert copies[0].id not in l2r["item"]
            assert l2r["item"][local_id] == remote_id
        else:  # defer-later
            assert res.deferred_conflicts == 1
            assert res.applied_count == 0
            assert local_svc.db.get_item(local_id).title == "Local Title"
            assert server_svc.db.get_item(remote_id).title == "Remote Title"
            assert len(mirror.list_open_conflicts()) == 1
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolution",
    ["keep-local", "accept-remote", "duplicate-fork", "defer-later"],
)
async def test_local_deleted_remote_modified_conflict_all_resolutions(resolution: str):
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_id, remote_id = await _seed_synced_pair(local_svc, server_svc, mirror)

        # Delete locally, modify remotely
        assert local_svc.db.soft_delete_item(local_id) is True
        server_svc.db.update_item(remote_id, {"title": "Remote Survivor", "description": "Edited"})

        plan = await mirror.preview(now=FIXED_NOW)
        assert len(plan.conflicts) == 1
        conflict = plan.conflicts[0]
        assert conflict.kind == "local_deleted_remote_modified"

        res = await mirror.apply(plan, {conflict.conflict_key: resolution})
        assert res.errors == ()

        if resolution == "keep-local":
            assert res.resolved_conflicts == 1
            assert server_svc.db.get_item(remote_id, include_deleted=True).deleted_at is not None
            assert mirror.list_open_conflicts() == []
            next_plan = await mirror.preview(now=FIXED_NOW)
            assert next_plan.operations == ()
            assert next_plan.conflicts == ()
        elif resolution == "accept-remote":
            assert res.resolved_conflicts == 1
            assert mirror.list_open_conflicts() == []
            active_local = [
                i
                for i in local_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
                if i.deleted_at is None
            ]
            assert len(active_local) == 1
            restored = active_local[0]
            assert restored.id != local_id
            assert restored.title == "Remote Survivor"
            # Mapping superseded cleanly: old local_id evicted
            store = CalendarMirrorStore(sync_repo)
            l2r, r2l = store.load_identity_maps(plan.scope)
            assert local_id not in l2r["item"]
            assert l2r["item"][restored.id] == remote_id
            assert r2l["item"][remote_id] == restored.id
            next_plan = await mirror.preview(now=FIXED_NOW)
            assert next_plan.operations == ()
            assert next_plan.conflicts == ()
        elif resolution == "duplicate-fork":
            assert res.resolved_conflicts == 1
            assert mirror.list_open_conflicts() == []
            active_local = [
                i
                for i in local_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
                if i.deleted_at is None
            ]
            copies = [i for i in active_local if i.title == "Remote Survivor (Remote copy)"]
            assert len(copies) == 1
            # Remote item stays alive and old mapping is tombstoned (no re-delete or re-conflict)
            assert server_svc.db.get_item(remote_id).deleted_at is None
            next_plan = await mirror.preview(now=FIXED_NOW)
            assert next_plan.conflicts == ()
            assert not any(op.op_kind == "push_item_delete" for op in next_plan.operations)
        else:  # defer-later
            assert res.deferred_conflicts == 1
            assert server_svc.db.get_item(remote_id).deleted_at is None
            assert local_svc.db.get_item(local_id, include_deleted=True).deleted_at is not None
            assert len(mirror.list_open_conflicts()) == 1
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolution",
    ["keep-local", "accept-remote", "duplicate-fork", "defer-later"],
)
async def test_remote_deleted_local_modified_conflict_all_resolutions(resolution: str):
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_id, remote_id = await _seed_synced_pair(local_svc, server_svc, mirror)

        # Delete remotely, modify locally
        assert server_svc.db.soft_delete_item(remote_id) is True
        local_svc.db.update_item(local_id, {"title": "Local Survivor", "description": "Edited"})

        plan = await mirror.preview(now=FIXED_NOW)
        assert len(plan.conflicts) == 1
        conflict = plan.conflicts[0]
        assert conflict.kind == "remote_deleted_local_modified"

        res = await mirror.apply(plan, {conflict.conflict_key: resolution})
        assert res.errors == ()

        if resolution in ("keep-local", "duplicate-fork"):
            assert res.resolved_conflicts == 1
            assert mirror.list_open_conflicts() == []
            active_remote = [
                i
                for i in server_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
                if i.deleted_at is None
            ]
            assert len(active_remote) == 1
            recreated = active_remote[0]
            assert recreated.id != remote_id
            assert recreated.title == "Local Survivor"
            # Mapping superseded cleanly: old remote_id evicted
            store = CalendarMirrorStore(sync_repo)
            l2r, r2l = store.load_identity_maps(plan.scope)
            assert remote_id not in r2l["item"]
            assert l2r["item"][local_id] == recreated.id
            assert r2l["item"][recreated.id] == local_id
            next_plan = await mirror.preview(now=FIXED_NOW)
            assert next_plan.operations == ()
            assert next_plan.conflicts == ()
        elif resolution == "accept-remote":
            assert res.resolved_conflicts == 1
            assert mirror.list_open_conflicts() == []
            assert local_svc.db.get_item(local_id, include_deleted=True).deleted_at is not None
            next_plan = await mirror.preview(now=FIXED_NOW)
            assert next_plan.operations == ()
            assert next_plan.conflicts == ()
        else:  # defer-later
            assert res.deferred_conflicts == 1
            assert local_svc.db.get_item(local_id).deleted_at is None
            assert len(mirror.list_open_conflicts()) == 1
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_convergent_edit_advances_baseline_and_clean_deletes_propagate():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_id, remote_id = await _seed_synced_pair(local_svc, server_svc, mirror)

        # Identical edits on both sides -> advance_baseline, zero conflicts
        local_svc.db.update_item(local_id, {"title": "Converged"})
        server_svc.db.update_item(remote_id, {"title": "Converged"})
        plan = await mirror.preview(now=FIXED_NOW)
        assert plan.conflicts == ()
        assert [op.op_kind for op in plan.operations] == ["advance_baseline"]
        await mirror.apply(plan)
        assert (await mirror.preview(now=FIXED_NOW)).operations == ()

        # Clean remote delete (local unchanged) -> pull_item_delete
        assert server_svc.db.soft_delete_item(remote_id) is True
        plan_del = await mirror.preview(now=FIXED_NOW)
        assert plan_del.conflicts == ()
        assert [op.op_kind for op in plan_del.operations] == ["pull_item_delete"]
        await mirror.apply(plan_del)
        assert local_svc.db.get_item(local_id, include_deleted=True).deleted_at is not None
        assert (await mirror.preview(now=FIXED_NOW)).operations == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


# ---------------------------------------------------------------------------
# 3. Partial-window (partial=True) & out-of-window delete safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_partial_window_and_out_of_window_suppress_pull_item_delete():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_id, remote_id = await _seed_synced_pair(local_svc, server_svc, mirror)

        # Case A: remote_partial=True suppresses pull_item_delete even if remote missing
        assert server_svc.db.soft_delete_item(remote_id) is True
        server_svc.partial_override = True

        plan_partial = await mirror.preview(now=FIXED_NOW)
        assert plan_partial.remote_partial is True
        assert not any(op.op_kind == "pull_item_delete" for op in plan_partial.operations)
        assert plan_partial.conflicts == ()
        assert len(plan_partial.warnings) >= 1
        assert local_svc.db.get_item(local_id).deleted_at is None

        # Case B: mapped item whose baseline anchor is outside the scanned window
        server_svc.partial_override = False
        local_svc2, server_svc2, sync_repo2, mirror2 = _make_harness()
        try:
            loc_id2, _rem_id2 = await _seed_synced_pair(local_svc2, server_svc2, mirror2)
            # Preview at a future date far past 2026-12-25 so item is outside window!
            far_future = FIXED_NOW + timedelta(days=200)
            plan_oow = await mirror2.preview(window_days=30, now=far_future)
            assert not any(op.op_kind == "pull_item_delete" for op in plan_oow.operations)
            assert plan_oow.conflicts == ()
            assert any("outside" in w.lower() or "window" in w.lower() for w in plan_oow.warnings)
            assert local_svc2.db.get_item(loc_id2).deleted_at is None
        finally:
            _close_harness(local_svc2, server_svc2, sync_repo2)
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


# ---------------------------------------------------------------------------
# 4. Ownership & recurrence guardrails
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_provider_owned_and_linked_projections_are_strictly_excluded():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_cal = local_svc.db.create_calendar(name="Local Cal", timezone="UTC")
        local_svc.db.create_item(
            calendar_id=local_cal.id,
            kind="event",
            title="Local CalDAV External",
            start_at="2026-12-22T09:00:00Z",
            end_at="2026-12-22T10:00:00Z",
            source_owner=CALENDAR_SOURCE_OWNER_PROVIDER,
            provider_owned=True,
        )
        local_svc.db.create_item(
            calendar_id=local_cal.id,
            kind="event",
            title="Local Projected Reminder",
            start_at="2026-12-22T11:00:00Z",
            source_owner=CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
        )

        remote_cal = server_svc.db.create_calendar(name="Remote Cal", timezone="UTC")
        server_svc.db.create_item(
            calendar_id=remote_cal.id,
            kind="event",
            title="Remote CalDAV External",
            start_at="2026-12-23T09:00:00Z",
            end_at="2026-12-23T10:00:00Z",
            source_owner=CALENDAR_SOURCE_OWNER_PROVIDER,
            provider_owned=True,
        )
        server_svc.extra_projections.append(
            CalendarViewItemResponse(
                id="projection:scheduled_task:task-9",
                title="Remote Scheduled Task",
                kind="event",
                source_owner=CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
                start_at="2026-12-23T12:00:00Z",
                read_only_reason="linked_projection",
            )
        )

        plan = await mirror.preview(now=FIXED_NOW)
        # Only the 2 calendars should be planned; zero item ops!
        assert all(op.entity_type == "calendar" for op in plan.operations)
        skipped_titles = {s.title for s in plan.skipped}
        assert skipped_titles == {
            "Local CalDAV External",
            "Local Projected Reminder",
            "Remote CalDAV External",
            "Remote Scheduled Task",
        }

        await mirror.apply(plan)
        # Verify none of the provider/projection items were copied to the other DB
        assert len(local_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)) == 2
        assert len(server_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)) == 1
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_local_recurring_item_pushes_once_and_server_recurring_occurrences_skip():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_cal = local_svc.db.create_calendar(name="Standups", timezone="UTC")
        local_rec = local_svc.db.create_item(
            calendar_id=local_cal.id,
            kind="event",
            title="Daily Standup",
            start_at="2026-12-22T09:00:00Z",
            end_at="2026-12-22T09:15:00Z",
            recurrence={"rrule": "FREQ=DAILY;COUNT=3", "timezone": "UTC"},
        )

        remote_cal = server_svc.db.create_calendar(name="Remote Series", timezone="UTC")
        server_svc.db.create_item(
            calendar_id=remote_cal.id,
            kind="event",
            title="Remote Weekly Sync",
            start_at="2026-12-22T15:00:00Z",
            end_at="2026-12-22T16:00:00Z",
            recurrence={"rrule": "FREQ=WEEKLY;COUNT=3", "timezone": "UTC"},
        )

        plan1 = await mirror.preview(now=FIXED_NOW)
        push_ops = [op for op in plan1.operations if op.op_kind == "push_item_create"]
        assert len(push_ops) == 1
        assert push_ops[0].local_id == local_rec.id
        assert push_ops[0].payload.get("recurring_push_only") is True
        assert push_ops[0].payload["snapshot"]["recurrence"]["rrule"] == "FREQ=DAILY;COUNT=3"

        # Remote recurring occurrences must be skipped (deduplicated to 1 entry)
        remote_rec_skips = [s for s in plan1.skipped if s.title == "Remote Weekly Sync"]
        assert len(remote_rec_skips) == 1
        assert "recurring" in remote_rec_skips[0].reason.lower()

        await mirror.apply(plan1)

        # Verify server received the recurring series WITH its recurrence rule
        srv_items = [
            i
            for i in server_svc.db.list_items_for_mirror(plan1.window_start, plan1.window_end)
            if i.title == "Daily Standup"
        ]
        assert len(srv_items) == 1
        srv_rec = server_svc.db.list_recurrences_for_items([srv_items[0].id])
        assert srv_items[0].id in srv_rec
        assert srv_rec[srv_items[0].id].rrule == "FREQ=DAILY;COUNT=3"

        # Subsequent preview skips both recurring series with zero duplicates & zero item ops
        plan2 = await mirror.preview(now=FIXED_NOW)
        assert plan2.operations == ()
        assert plan2.conflicts == ()
        skip_titles = {s.title for s in plan2.skipped}
        assert "Daily Standup" in skip_titles
        assert "Remote Weekly Sync" in skip_titles
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


# ---------------------------------------------------------------------------
# 5. Crash-resume recovery & deduplication
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_crash_after_remote_create_before_mapping_resumes_without_duplicate():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_cal = local_svc.db.create_calendar(name="Crash Cal", timezone="UTC")
        local_svc.db.create_item(
            calendar_id=local_cal.id,
            kind="event",
            title="Crash Test Event",
            start_at="2026-12-22T10:00:00Z",
            end_at="2026-12-22T11:00:00Z",
            local_tags=["important"],
            metadata={"keep": "yes"},
        )

        plan = await mirror.preview(now=FIXED_NOW)

        # Simulate crash RIGHT AFTER remote POST /items succeeds, BEFORE mapping commits!
        crashed = False

        def _crash_once(_resp: CalendarItemResponse) -> None:
            nonlocal crashed
            if not crashed:
                crashed = True
                raise RuntimeError("simulated power loss after POST /items")

        server_svc.after_create_item = _crash_once

        with pytest.raises(RuntimeError, match="simulated power loss"):
            await mirror.apply(plan)

        assert server_svc.create_item_calls == 1
        pending = mirror.pending_journal()
        assert pending is not None
        assert any(s.status == "in_progress" for s in pending.steps)

        # Attempting a fresh apply() while a pending journal exists raises CalendarSyncError
        with pytest.raises(CalendarSyncError, match="pending"):
            await mirror.apply(plan)

        # Resume must detect the already-created remote item via tldw_mirror_uuid
        # and bind WITHOUT calling server.create_item a second time!
        server_svc.after_create_item = None
        resumed = await mirror.resume_pending_journal()
        assert resumed.resumed is True
        assert resumed.errors == ()
        assert mirror.pending_journal() is None
        assert server_svc.create_item_calls == 1  # ZERO duplicate remote creates!

        srv_items = server_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
        assert len(srv_items) == 1
        assert srv_items[0].title == "Crash Test Event"
        assert srv_items[0].metadata["keep"] == "yes"
        assert set(srv_items[0].local_tags) == {"important"}

        # Next preview is completely clean
        plan2 = await mirror.preview(now=FIXED_NOW)
        assert plan2.operations == ()
        assert plan2.conflicts == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_crash_mid_batch_skips_completed_steps_and_finishes_remaining():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_cal = local_svc.db.create_calendar(name="Batch Cal", timezone="UTC")
        for idx in range(3):
            local_svc.db.create_item(
                calendar_id=local_cal.id,
                kind="event",
                title=f"Batch Event {idx + 1}",
                start_at=f"2026-12-2{idx + 2}T10:00:00Z",
                end_at=f"2026-12-2{idx + 2}T11:00:00Z",
            )

        plan = await mirror.preview(now=FIXED_NOW)
        assert len(plan.operations) == 4  # 1 calendar + 3 items

        # Crash before the 2nd item create (after calendar + item 1 succeeded)
        item_attempts = 0

        def _fail_second_item(_req: CalendarItemCreateRequest) -> None:
            nonlocal item_attempts
            item_attempts += 1
            if item_attempts == 2:
                raise RuntimeError("network drop on item 2")

        server_svc.before_create_item = _fail_second_item

        with pytest.raises(RuntimeError, match="network drop"):
            await mirror.apply(plan)

        pending = mirror.pending_journal()
        assert pending is not None
        done_steps = [s for s in pending.steps if s.status == "done"]
        assert len(done_steps) == 2  # calendar create + item 1

        server_svc.before_create_item = None
        resumed = await mirror.resume_pending_journal()
        assert resumed.resumed is True
        assert resumed.skipped_count == 2
        assert resumed.applied_count == 2
        assert mirror.pending_journal() is None

        srv_items = server_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
        assert {i.title for i in srv_items} == {
            "Batch Event 1",
            "Batch Event 2",
            "Batch Event 3",
        }
        # Local DB remains completely intact
        loc_items = local_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
        assert len(loc_items) == 3

        assert (await mirror.preview(now=FIXED_NOW)).operations == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_overlay_link_diff_and_append_only_annotations_and_push_delete():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_id, remote_id = await _seed_synced_pair(local_svc, server_svc, mirror)

        # Remove initial link on local, add a new link, and add a new annotation
        existing_links = local_svc.db.list_links(local_id)
        assert len(existing_links) == 1
        local_svc.db.delete_link(local_id, existing_links[0].id)
        local_svc.db.create_link(
            local_id,
            target_type="media",
            target_id="media-77",
            label="Recording",
            url="tldw://media/77",
        )
        local_svc.db.create_annotation(
            local_id, LOCAL_OWNER_USER_ID, body="Follow-up note", tags=["after"]
        )
        # Also update actor-local empty-body tag overlay on local
        local_svc.db.update_item(local_id, {"local_tags": ["updated-tag"]})
        local_svc.db.set_actor_local_tags(local_id, LOCAL_OWNER_USER_ID, ["updated-tag"])

        plan = await mirror.preview(now=FIXED_NOW)
        assert plan.conflicts == ()
        assert [op.op_kind for op in plan.operations] == ["push_item_update"]
        await mirror.apply(plan)

        # Verify server links diffed (old deleted, new created) & annotations appended without duplicates
        srv_links = server_svc.db.list_links(remote_id)
        assert [(l.target_type, l.target_id) for l in srv_links] == [("media", "media-77")]
        srv_anns = server_svc.db.list_annotations(remote_id, include_tag_overlays=False)
        assert sorted(a.body for a in srv_anns) == ["Base note", "Follow-up note"]
        assert set(server_svc.db.get_item(remote_id).local_tags) == {"updated-tag"}

        # Idempotent on next preview
        assert (await mirror.preview(now=FIXED_NOW)).operations == ()

        # Clean local delete (remote unchanged) -> push_item_delete
        assert local_svc.db.soft_delete_item(local_id) is True
        plan_del = await mirror.preview(now=FIXED_NOW)
        assert plan_del.conflicts == ()
        assert [op.op_kind for op in plan_del.operations] == ["push_item_delete"]
        await mirror.apply(plan_del)
        assert server_svc.db.get_item(remote_id, include_deleted=True).deleted_at is not None
        assert (await mirror.preview(now=FIXED_NOW)).operations == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_parent_calendar_create_failure_halts_cleanly_and_resumes():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_cal = local_svc.db.create_calendar(name="New Project", timezone="UTC")
        local_svc.db.create_item(
            calendar_id=local_cal.id,
            kind="event",
            title="Kickoff",
            start_at="2026-12-22T16:00:00Z",
            end_at="2026-12-22T17:00:00Z",
        )

        plan = await mirror.preview(now=FIXED_NOW)
        assert [op.op_kind for op in plan.operations] == [
            "push_calendar_create",
            "push_item_create",
        ]

        def _fail_cal(_req: CalendarCreateRequest) -> None:
            raise RuntimeError("server 503 during calendar create")

        server_svc.before_create_calendar = _fail_cal
        with pytest.raises(RuntimeError, match="server 503"):
            await mirror.apply(plan)

        # Item create was never attempted
        assert server_svc.create_item_calls == 0
        assert mirror.pending_journal() is not None

        # Clear fault and resume -> both calendar and dependent item succeed
        server_svc.before_create_calendar = None
        resumed = await mirror.resume_pending_journal()
        assert resumed.resumed is True
        assert resumed.applied_count == 2
        assert server_svc.create_item_calls == 1
        assert mirror.pending_journal() is None
        assert (await mirror.preview(now=FIXED_NOW)).operations == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_crash_after_local_pull_create_resumes_without_local_duplicate():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        remote_cal = server_svc.db.create_calendar(name="Remote Pull Cal", timezone="UTC")
        server_svc.db.create_item(
            calendar_id=remote_cal.id,
            kind="event",
            title="Pulled Event",
            start_at="2026-12-22T18:00:00Z",
            end_at="2026-12-22T19:00:00Z",
            metadata={"srv": "ok"},
        )

        plan = await mirror.preview(now=FIXED_NOW)

        # Inject crash on bind_identity_once for "item" right after local db.create_item
        orig_bind = mirror._store.bind_identity_once
        crashed = False

        def _faulty_bind(scope, entity_type, local_id, remote_id, details=None):
            nonlocal crashed
            if entity_type == "item" and not crashed:
                crashed = True
                raise RuntimeError("crash before item mapping commit")
            return orig_bind(scope, entity_type, local_id, remote_id, details=details)

        mirror._store.bind_identity_once = _faulty_bind  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="crash before item mapping commit"):
            await mirror.apply(plan)

        assert mirror.pending_journal() is not None
        # Local item was created once before crash
        assert len(local_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)) == 1

        mirror._store.bind_identity_once = orig_bind  # type: ignore[method-assign]
        resumed = await mirror.resume_pending_journal()
        assert resumed.resumed is True
        assert mirror.pending_journal() is None
        # Still exactly ONE local item (zero duplicates via tldw_mirror_uuid!)
        loc_items = local_svc.db.list_items_for_mirror(plan.window_start, plan.window_end)
        assert len(loc_items) == 1
        assert loc_items[0].title == "Pulled Event"
        assert loc_items[0].metadata["srv"] == "ok"
        assert (await mirror.preview(now=FIXED_NOW)).operations == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


# ---------------------------------------------------------------------------
# 6. Runtime policy enforcement (real ServicePolicyEnforcer)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_policy_enforcer_blocks_local_mode_and_allows_server_mode_without_deadlock():
    state_box = {
        "state": RuntimeSourceState(
            active_source="local",
            active_server_id=None,
            server_configured=False,
        )
    }
    enforcer = ServicePolicyEnforcer(state_provider=lambda: state_box["state"])
    local_svc, server_svc, sync_repo, mirror = _make_harness(policy_enforcer=enforcer)
    try:
        # Seed local calendar + item directly in DB
        cal = local_svc.db.create_calendar(name="Policy Cal", timezone="UTC")
        local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Policy Synced Event",
            start_at="2026-12-22T12:00:00Z",
            end_at="2026-12-22T13:00:00Z",
        )

        # In local mode, preview() must raise PolicyDeniedError for sync.v2.dry_run.server
        with pytest.raises(PolicyDeniedError) as exc_info:
            await mirror.preview(now=FIXED_NOW)
        assert exc_info.value.action_id == "sync.v2.dry_run.server"

        # Switch to authenticated, reachable server mode
        state_box["state"] = RuntimeSourceState(
            active_source="server",
            active_server_id="srv-prod",
            server_configured=True,
            server_reachability="reachable",
            server_reachability_checked_at=datetime.now(timezone.utc),
            server_auth_state="authenticated",
            server_auth_checked_at=datetime.now(timezone.utc),
        )

        # Must succeed end-to-end without *.local wrong_source deadlock!
        plan = await mirror.preview(now=FIXED_NOW)
        assert len(plan.operations) == 2
        res = await mirror.apply(plan)
        assert res.applied_count == 2
        assert res.errors == ()

        # Switching back to local mode blocks apply()/resume() with sync.v2.push.server
        state_box["state"] = RuntimeSourceState(
            active_source="local",
            active_server_id="srv-prod",
            server_configured=True,
        )
        with pytest.raises(PolicyDeniedError) as push_exc:
            await mirror.apply(plan)
        assert push_exc.value.action_id == "sync.v2.push.server"
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


# ---------------------------------------------------------------------------
# 7. Cold-boot laziness & lazy app_calendar_wiring.calendar_mirror_service
# ---------------------------------------------------------------------------


def test_calendar_mirror_service_wiring_is_lazy_and_creates_no_boot_dbs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from tldw_chatbook import app_service_wiring as _source_wiring
    from tldw_chatbook.app_calendar_wiring import CalendarServiceWiringMixin

    monkeypatch.setattr(_source_wiring, "get_user_data_dir", lambda: tmp_path)

    class _Host(CalendarServiceWiringMixin):
        def __init__(self) -> None:
            self.app_config: dict[str, Any] = {}
            self.service_policy_enforcer = None
            self.scheduling_service = None
            self.runtime_source_state = SimpleNamespace(
                active_source="server",
                active_server_id="srv-wired",
            )
            self._calendar_services_lock = threading.Lock()

    host = _Host()
    cal_db = tmp_path / "tldw_chatbook_calendar.db"
    sync_db = tmp_path / "tldw_chatbook_sync_state.db"

    # Construction creates neither DB and does not instantiate the mirror service
    assert host._calendar_mirror_service is None
    assert not cal_db.exists()
    assert not sync_db.exists()

    # First access lazily builds CalendarMirrorService with resolved scope
    svc = host.calendar_mirror_service
    assert isinstance(svc, CalendarMirrorService)
    assert host.calendar_mirror_service is svc
    assert not cal_db.exists()  # LocalCalendarService still does not open DB until used
    scope = svc._resolve_scope()
    assert scope.server_profile_id == "srv-wired"
    assert scope.source_authority == "server"

    # Clean up fallback repo if opened
    if getattr(host, "_calendar_mirror_sync_repo", None) is not None:
        host._calendar_mirror_sync_repo.close()


# ---------------------------------------------------------------------------
# 8. Review regression tests (Fix Round 1)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_calendar_crash_resume_does_not_adopt_preexisting_unmapped_calendar_by_name():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_personal = local_svc.db.create_calendar(name="Personal", timezone="UTC")
        local_svc.db.create_item(
            calendar_id=local_personal.id,
            kind="event",
            title="Local Personal Event",
            start_at="2026-12-22T10:00:00Z",
            end_at="2026-12-22T11:00:00Z",
        )
        remote_personal = server_svc.db.create_calendar(name="Personal", timezone="UTC")

        plan = await mirror.preview(now=FIXED_NOW)
        assert any(op.op_kind == "push_calendar_create" for op in plan.operations)
        assert any(op.op_kind == "pull_calendar_create" for op in plan.operations)

        # Fail BEFORE create_calendar persists a new server calendar
        def _fail_before_create(_req: CalendarCreateRequest) -> None:
            raise RuntimeError("transient 503 before POST /calendars")

        server_svc.before_create_calendar = _fail_before_create
        with pytest.raises(RuntimeError, match="transient 503"):
            await mirror.apply(plan)

        # Resume must create a NEW server calendar, NOT adopt pre-existing remote_personal!
        server_svc.before_create_calendar = None
        resumed = await mirror.resume_pending_journal()
        assert resumed.resumed is True
        assert resumed.errors == ()

        srv_cals = server_svc.db.list_calendars()
        assert len(srv_cals) == 2
        store = CalendarMirrorStore(sync_repo)
        l2r, r2l = store.load_identity_maps(plan.scope)
        assert l2r["calendar"][local_personal.id] != remote_personal.id
        assert r2l["calendar"][remote_personal.id] != local_personal.id
        assert (await mirror.preview(now=FIXED_NOW)).operations == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_local_deleted_and_remote_missing_guarded_against_partial_and_out_of_window():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_id, remote_id = await _seed_synced_pair(local_svc, server_svc, mirror)
        assert local_svc.db.soft_delete_item(local_id) is True

        # Case A: remote_partial=True with remote absent must NOT tombstone baseline
        assert server_svc.db.soft_delete_item(remote_id) is True
        server_svc.partial_override = True
        plan_partial = await mirror.preview(now=FIXED_NOW)
        assert not any(op.op_kind == "advance_baseline" for op in plan_partial.operations)
        assert any("partial" in w.lower() for w in plan_partial.warnings)

        # Case B: out-of-window anchor with local deleted & remote absent must NOT tombstone
        server_svc.partial_override = False
        far_future = FIXED_NOW + timedelta(days=200)
        plan_oow = await mirror.preview(window_days=30, now=far_future)
        assert not any(op.op_kind == "advance_baseline" for op in plan_oow.operations)
        assert any("outside" in w.lower() or "window" in w.lower() for w in plan_oow.warnings)
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_all_day_item_on_window_boundary_suppresses_pull_item_delete():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        # For window_days=30 at FIXED_NOW (2026-12-21):
        # lookback = 15 -> win_start_d = 2026-12-06, win_end_d = 2027-01-05
        cal = local_svc.db.create_calendar(name="AllDay Cal", timezone="UTC")
        start_boundary = local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Start Boundary AllDay",
            start_at="2026-12-06",
            end_at="2026-12-06",
            all_day=True,
        )
        end_boundary = local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="End Boundary AllDay",
            start_at="2027-01-05",
            end_at="2027-01-05",
            all_day=True,
        )

        # Initial sync over a wide window so both items are synced & baselined
        plan_init = await mirror.preview(window_days=365, now=FIXED_NOW)
        await mirror.apply(plan_init)
        store = CalendarMirrorStore(sync_repo)
        l2r, _ = store.load_identity_maps(plan_init.scope)
        rem_start_id = l2r["item"][start_boundary.id]
        rem_end_id = l2r["item"][end_boundary.id]

        # Delete both on server, then preview over the 30-day window where they sit on exact boundaries
        assert server_svc.db.soft_delete_item(rem_start_id) is True
        assert server_svc.db.soft_delete_item(rem_end_id) is True

        plan_boundary = await mirror.preview(window_days=30, now=FIXED_NOW)
        assert not any(op.op_kind == "pull_item_delete" for op in plan_boundary.operations)
        assert len(plan_boundary.warnings) >= 2
        assert local_svc.db.get_item(start_boundary.id).deleted_at is None
        assert local_svc.db.get_item(end_boundary.id).deleted_at is None
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


def test_wiring_resolves_active_server_context_and_workspace_registry_lazily(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from contextlib import nullcontext

    from tldw_chatbook import app_service_wiring as _source_wiring
    from tldw_chatbook.app_calendar_wiring import CalendarServiceWiringMixin
    from tldw_chatbook.DB import base_db as _base_db

    monkeypatch.setattr(_source_wiring, "get_user_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        _base_db,
        "operation_owned_connection",
        lambda _db, read_only=True: nullcontext(),
    )

    class _FakeWorkspaceRegistry:
        db = object()

        def get_active_workspace(self) -> Any:
            return SimpleNamespace(workspace_id="ws-registry-42")

    class _FakeContextProvider:
        def get_active_context(self) -> Any:
            return SimpleNamespace(
                active_server_id="srv-ctx-9",
                auth_token="secret-token-value",
                credential_source="credential_store:bearer_token",
            )

    class _Host(CalendarServiceWiringMixin):
        def __init__(self) -> None:
            self.app_config: dict[str, Any] = {}
            self.service_policy_enforcer = None
            self.scheduling_service = None
            self.server_context_provider = _FakeContextProvider()
            self.workspace_registry_service = _FakeWorkspaceRegistry()
            self._calendar_services_lock = threading.Lock()

    host = _Host()
    cal_db = tmp_path / "tldw_chatbook_calendar.db"
    sync_db = tmp_path / "tldw_chatbook_sync_state.db"
    assert not cal_db.exists()
    assert not sync_db.exists()

    svc = host.calendar_mirror_service
    scope = svc._resolve_scope()
    assert scope.server_profile_id == "srv-ctx-9"
    assert scope.workspace_scope == "ws-registry-42"
    assert scope.authenticated_principal_id is not None
    assert "secret-token-value" not in scope.authenticated_principal_id
    assert not cal_db.exists()

    if getattr(host, "_calendar_mirror_sync_repo", None) is not None:
        host._calendar_mirror_sync_repo.close()


@pytest.mark.asyncio
async def test_unmapped_remote_item_with_missing_or_archived_calendar_is_skipped():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        archived_cal = server_svc.db.create_calendar(
            name="Old Archived Cal",
            timezone="UTC",
            archived_at="2026-01-01T00:00:00Z",
        )
        # Inject remote agenda items referencing an archived/unknown calendar and calendar_id=None
        server_svc.extra_projections.append(
            CalendarViewItemResponse(
                id="archived:888",
                title="Archived Cal Event",
                kind="event",
                source_owner="tldw",
                calendar_id=archived_cal.id,
                calendar_item_id=888,
                start_at="2026-12-22T12:00:00Z",
                end_at="2026-12-22T13:00:00Z",
            )
        )
        server_svc.extra_projections.append(
            CalendarViewItemResponse(
                id="orphan:999",
                title="Orphan No-Calendar Event",
                kind="event",
                source_owner="tldw",
                calendar_id=None,
                calendar_item_id=999,
                start_at="2026-12-22T14:00:00Z",
            )
        )

        plan = await mirror.preview(now=FIXED_NOW)
        assert not any(op.op_kind == "pull_item_create" for op in plan.operations)
        skipped_by_title = {s.title: s.reason for s in plan.skipped}
        assert skipped_by_title.get("Archived Cal Event") == "archived_or_unknown_calendar"
        assert skipped_by_title.get("Orphan No-Calendar Event") == "archived_or_unknown_calendar"

        # apply() succeeds cleanly without jamming on missing parent calendar
        res = await mirror.apply(plan)
        assert res.errors == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_superseded_ids_preserved_across_alternating_local_and_remote_recreates():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        l1, r1 = await _seed_synced_pair(local_svc, server_svc, mirror)

        # Round 1: delete local L1, edit remote R1 -> accept-remote creates L2 superseding L1
        assert local_svc.db.soft_delete_item(l1) is True
        server_svc.db.update_item(r1, {"title": "Round 1 Remote"})
        plan1 = await mirror.preview(now=FIXED_NOW)
        assert len(plan1.conflicts) == 1
        await mirror.apply(plan1, {plan1.conflicts[0].conflict_key: "accept-remote"})

        store = CalendarMirrorStore(sync_repo)
        l2r_1, r2l_1 = store.load_identity_maps(plan1.scope)
        l2 = r2l_1["item"][r1]
        assert l2 != l1
        assert l1 not in l2r_1["item"]

        # Round 2: delete remote R1, edit local L2 -> keep-local creates R2 superseding R1
        # AND must preserve superseded_local_ids=[L1]!
        assert server_svc.db.soft_delete_item(r1) is True
        local_svc.db.update_item(l2, {"title": "Round 2 Local"})
        plan2 = await mirror.preview(now=FIXED_NOW)
        assert len(plan2.conflicts) == 1
        await mirror.apply(plan2, {plan2.conflicts[0].conflict_key: "keep-local"})

        l2r_2, r2l_2 = store.load_identity_maps(plan2.scope)
        r2 = l2r_2["item"][l2]
        assert r2 != r1
        assert l1 not in l2r_2["item"]
        assert r1 not in r2l_2["item"]
        assert l2r_2["item"] == {l2: r2}
        assert r2l_2["item"] == {r2: l2}

        baselines = store.load_baselines(plan2.scope)
        entry = baselines[f"item:{l2}"]
        assert l1 in entry.get("superseded_local_ids", [])
        assert r1 in entry.get("superseded_remote_ids", [])
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_push_item_update_preserves_remote_metadata_and_mirror_uuid():
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_id, remote_id = await _seed_synced_pair(local_svc, server_svc, mirror)

        # Remote has tldw_mirror_uuid from initial push; add a server-only metadata key too
        rem_row = server_svc.db.get_item(remote_id)
        orig_uuid = rem_row.metadata.get(MIRROR_UUID_METADATA_KEY)
        assert orig_uuid
        server_svc.db.update_item(
            remote_id,
            {"metadata": {**rem_row.metadata, "server_only_key": "keep-me-remote"}},
        )

        # Case A: one-sided local update (push_item_update)
        local_svc.db.update_item(
            local_id,
            {
                "title": "Updated Locally",
                "metadata": {"origin": "seed", "local_added": True},
            },
        )
        plan1 = await mirror.preview(now=FIXED_NOW)
        assert [op.op_kind for op in plan1.operations] == ["push_item_update"]
        await mirror.apply(plan1)

        rem_after = server_svc.db.get_item(remote_id)
        assert rem_after.title == "Updated Locally"
        assert rem_after.metadata.get(MIRROR_UUID_METADATA_KEY) == orig_uuid
        assert rem_after.metadata.get("server_only_key") == "keep-me-remote"
        assert rem_after.metadata.get("local_added") is True
        assert "item_start_at" not in rem_after.metadata
        assert "timezone" not in rem_after.metadata

        # Case B: both_modified resolved with keep-local also preserves remote metadata
        local_svc.db.update_item(local_id, {"title": "Conflict Local Winner"})
        server_svc.db.update_item(remote_id, {"title": "Conflict Remote Loser"})
        plan2 = await mirror.preview(now=FIXED_NOW)
        assert len(plan2.conflicts) == 1
        await mirror.apply(plan2, {plan2.conflicts[0].conflict_key: "keep-local"})

        rem_after_conflict = server_svc.db.get_item(remote_id)
        assert rem_after_conflict.title == "Conflict Local Winner"
        assert rem_after_conflict.metadata.get(MIRROR_UUID_METADATA_KEY) == orig_uuid
        assert rem_after_conflict.metadata.get("server_only_key") == "keep-me-remote"
        assert "item_start_at" not in rem_after_conflict.metadata
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


# ---------------------------------------------------------------------------
# Final Review Fix Wave regressions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mapped_item_ownership_and_recurrence_transitions_are_not_deletions():
    """Mapped tldw items transitioning to provider_owned or recurring never emit deletes/conflicts."""
    # Case 1: Mapped item transitions to provider_owned=True locally
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        l1, r1 = await _seed_synced_pair(local_svc, server_svc, mirror)
        with local_svc.db.transaction() as conn:
            conn.execute(
                "UPDATE calendar_items SET provider_owned = 1, source_owner = ? WHERE id = ?",
                (CALENDAR_SOURCE_OWNER_PROVIDER, l1),
            )
        plan_local_prov = await mirror.preview(now=FIXED_NOW)
        assert not any(
            op.op_kind in {"push_item_delete", "pull_item_delete"}
            for op in plan_local_prov.operations
        )
        assert plan_local_prov.conflicts == ()
        assert any(s.side == "local" and s.reason == "provider_owned" for s in plan_local_prov.skipped)

        # Even if server also edited r1, still no delete-vs-modify conflict
        server_svc.db.update_item(r1, {"title": "Edited on Server"})
        plan_local_prov_edited = await mirror.preview(now=FIXED_NOW)
        assert not any(
            op.op_kind in {"push_item_delete", "pull_item_delete"}
            for op in plan_local_prov_edited.operations
        )
        assert plan_local_prov_edited.conflicts == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)

    # Case 2: Mapped item transitions to provider remotely
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        l2, r2 = await _seed_synced_pair(local_svc, server_svc, mirror)
        with server_svc.db.transaction() as conn:
            conn.execute(
                "UPDATE calendar_items SET provider_owned = 1, source_owner = ? WHERE id = ?",
                (CALENDAR_SOURCE_OWNER_PROVIDER, r2),
            )
        plan_rem_prov = await mirror.preview(now=FIXED_NOW)
        assert not any(
            op.op_kind in {"push_item_delete", "pull_item_delete"}
            for op in plan_rem_prov.operations
        )
        assert plan_rem_prov.conflicts == ()
        assert any(s.side == "remote" and s.reason == "provider_owned" for s in plan_rem_prov.skipped)

        # Even if local also edited l2, still no delete-vs-modify conflict
        local_svc.db.update_item(l2, {"title": "Edited Locally"})
        plan_rem_prov_edited = await mirror.preview(now=FIXED_NOW)
        assert not any(
            op.op_kind in {"push_item_delete", "pull_item_delete"}
            for op in plan_rem_prov_edited.operations
        )
        assert plan_rem_prov_edited.conflicts == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)

    # Case 3: Mapped non-recurring item transitions to recurring (recurrence_id is not None) remotely
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        l3, r3 = await _seed_synced_pair(local_svc, server_svc, mirror)
        with server_svc.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO calendar_recurrences (calendar_item_id, rrule, timezone, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    r3,
                    "FREQ=WEEKLY;COUNT=3",
                    "UTC",
                    "2026-12-21T12:00:00Z",
                    "2026-12-21T12:00:00Z",
                ),
            )
        plan_rem_rec = await mirror.preview(now=FIXED_NOW)
        assert not any(
            op.op_kind in {"push_item_delete", "pull_item_delete"}
            for op in plan_rem_rec.operations
        )
        assert plan_rem_rec.conflicts == ()
        assert any(
            s.side == "remote" and "recurring" in s.reason.lower()
            for s in plan_rem_rec.skipped
        )

        # Even if local also edited l3, still no delete-vs-modify conflict
        local_svc.db.update_item(l3, {"title": "Local Edit After Remote Recurrence"})
        plan_rem_rec_edited = await mirror.preview(now=FIXED_NOW)
        assert not any(
            op.op_kind in {"push_item_delete", "pull_item_delete"}
            for op in plan_rem_rec_edited.operations
        )
        assert plan_rem_rec_edited.conflicts == ()
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_apply_rejects_live_scope_drift_since_preview():
    """apply() must verify live scope matches plan.scope and fail closed with zero mutations."""
    local_svc = LocalCalendarService(db_path=":memory:")
    server_svc = FakeServerCalendarService()
    sync_repo = SyncStateRepository(":memory:")
    current_scope = CalendarMirrorScope(
        server_profile_id="srv-alpha",
        authenticated_principal_id="user-1",
        workspace_scope="ws-1",
    )
    mirror = CalendarMirrorService(
        local_service=local_svc,
        server_service=server_svc,
        sync_state_repo=sync_repo,
        scope_provider=lambda: current_scope,
    )
    try:
        local_cal = local_svc.db.create_calendar(name="Scope Drift Cal", timezone="UTC")
        local_svc.db.create_item(
            calendar_id=local_cal.id,
            kind="event",
            title="Should Not Push After Drift",
            start_at="2026-12-22T10:00:00Z",
            end_at="2026-12-22T11:00:00Z",
        )
        plan = await mirror.preview(now=FIXED_NOW)
        assert len(plan.operations) == 2

        # Active workspace/server changes between preview() and apply()
        current_scope = CalendarMirrorScope(
            server_profile_id="srv-beta",
            authenticated_principal_id="user-1",
            workspace_scope="ws-2",
        )
        with pytest.raises(
            CalendarSyncError,
            match="Active server or workspace scope changed since preview; refresh preview before applying.",
        ):
            await mirror.apply(plan)

        # Zero mutations occurred on the server
        assert server_svc.create_item_calls == 0
        assert server_svc.db.list_calendars() == []
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_pull_and_fork_strip_view_synthesized_metadata_keys():
    """timezone, item_start_at, and item_due_at are stripped on pull create/update and both forks."""
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        # 1. pull_item_create: server has a dated event (view injects timezone & item_start_at)
        #    and a dated todo (view injects timezone & item_due_at)
        rem_cal = server_svc.db.create_calendar(name="Remote Meta Cal", timezone="UTC")
        rem_event = server_svc.db.create_item(
            calendar_id=rem_cal.id,
            kind="event",
            title="Remote Pulled Event",
            start_at="2026-12-22T10:00:00Z",
            end_at="2026-12-22T11:00:00Z",
            timezone="America/New_York",
            metadata={"server_custom": "v1"},
        )
        rem_todo = server_svc.db.create_item(
            calendar_id=rem_cal.id,
            kind="todo",
            title="Remote Pulled Todo",
            due_at="2026-12-23T18:00:00Z",
            timezone="America/New_York",
            metadata={"todo_key": "t1"},
        )

        plan_pull = await mirror.preview(now=FIXED_NOW)
        await mirror.apply(plan_pull)
        store = CalendarMirrorStore(sync_repo)
        _, r2l = store.load_identity_maps(plan_pull.scope)
        loc_event_id = r2l["item"][rem_event.id]
        loc_todo_id = r2l["item"][rem_todo.id]

        for lid in (loc_event_id, loc_todo_id):
            row = local_svc.db.get_item(lid)
            assert "timezone" not in row.metadata
            assert "item_start_at" not in row.metadata
            assert "item_due_at" not in row.metadata
        assert local_svc.db.get_item(loc_event_id).metadata.get("server_custom") == "v1"
        assert local_svc.db.get_item(loc_todo_id).metadata.get("todo_key") == "t1"

        # 2. pull_item_update
        server_svc.db.update_item(
            rem_event.id,
            {"title": "Remote Updated Event", "metadata": {"server_custom": "v2"}},
        )
        plan_upd = await mirror.preview(now=FIXED_NOW)
        assert [op.op_kind for op in plan_upd.operations] == ["pull_item_update"]
        await mirror.apply(plan_upd)
        loc_after_upd = local_svc.db.get_item(loc_event_id)
        assert loc_after_upd.metadata.get("server_custom") == "v2"
        assert "timezone" not in loc_after_upd.metadata
        assert "item_start_at" not in loc_after_upd.metadata
        assert "item_due_at" not in loc_after_upd.metadata

        # 3. duplicate-fork on both_modified
        local_svc.db.update_item(loc_event_id, {"title": "Local Fork Edit"})
        server_svc.db.update_item(
            rem_event.id,
            {"title": "Remote Fork Edit", "metadata": {"server_custom": "v3"}},
        )
        plan_both = await mirror.preview(now=FIXED_NOW)
        assert len(plan_both.conflicts) == 1
        assert plan_both.conflicts[0].kind == "both_modified"
        await mirror.apply(plan_both, {plan_both.conflicts[0].conflict_key: "duplicate-fork"})

        loc_after_both = local_svc.db.get_item(loc_event_id)
        assert loc_after_both.title == "Remote Fork Edit"
        assert "timezone" not in loc_after_both.metadata
        assert "item_start_at" not in loc_after_both.metadata
        assert "item_due_at" not in loc_after_both.metadata

        # 4. duplicate-fork on local_deleted_remote_modified
        assert local_svc.db.soft_delete_item(loc_todo_id) is True
        server_svc.db.update_item(
            rem_todo.id,
            {"title": "Remote Todo Modified After Local Delete", "metadata": {"todo_key": "t2"}},
        )
        plan_del_mod = await mirror.preview(now=FIXED_NOW)
        assert len(plan_del_mod.conflicts) == 1
        assert plan_del_mod.conflicts[0].kind == "local_deleted_remote_modified"
        await mirror.apply(plan_del_mod, {plan_del_mod.conflicts[0].conflict_key: "duplicate-fork"})

        forked_rows = [
            row
            for row in local_svc.db.list_items_for_mirror(plan_del_mod.window_start, plan_del_mod.window_end)
            if row.title.endswith("(Remote copy)")
        ]
        assert len(forked_rows) == 1
        assert forked_rows[0].metadata.get("todo_key") == "t2"
        assert "timezone" not in forked_rows[0].metadata
        assert "item_start_at" not in forked_rows[0].metadata
        assert "item_due_at" not in forked_rows[0].metadata
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_baseline_all_day_kept_fresh_across_updates_advance_and_fork():
    """all_day stays fresh in baselines after push/pull update, advance_baseline, and both_modified fork."""
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        l1, r1 = await _seed_synced_pair(local_svc, server_svc, mirror)
        store = CalendarMirrorStore(sync_repo)

        # 1. push_item_update flips all_day False -> True
        local_svc.db.update_item(
            l1,
            {"start_at": "2026-12-22", "end_at": "2026-12-22", "all_day": True},
        )
        plan1 = await mirror.preview(now=FIXED_NOW)
        assert [op.op_kind for op in plan1.operations] == ["push_item_update"]
        await mirror.apply(plan1)
        assert store.load_baselines(plan1.scope)[f"item:{l1}"]["all_day"] is True

        # 2. pull_item_update flips all_day True -> False
        server_svc.db.update_item(
            r1,
            {
                "start_at": "2026-12-22T10:00:00Z",
                "end_at": "2026-12-22T11:00:00Z",
                "all_day": False,
            },
        )
        plan2 = await mirror.preview(now=FIXED_NOW)
        assert [op.op_kind for op in plan2.operations] == ["pull_item_update"]
        await mirror.apply(plan2)
        assert store.load_baselines(plan2.scope)[f"item:{l1}"]["all_day"] is False

        # 3. advance_baseline (both sides converge to all_day=True)
        local_svc.db.update_item(
            l1,
            {"start_at": "2026-12-23", "end_at": "2026-12-23", "all_day": True},
        )
        server_svc.db.update_item(
            r1,
            {"start_at": "2026-12-23", "end_at": "2026-12-23", "all_day": True},
        )
        plan3 = await mirror.preview(now=FIXED_NOW)
        assert [op.op_kind for op in plan3.operations] == ["advance_baseline"]
        await mirror.apply(plan3)
        assert store.load_baselines(plan3.scope)[f"item:{l1}"]["all_day"] is True

        # 4. both_modified duplicate-fork updates baseline all_day to remote's False
        local_svc.db.update_item(l1, {"title": "Local AllDay"})
        server_svc.db.update_item(
            r1,
            {
                "title": "Remote Timed",
                "start_at": "2026-12-23T14:00:00Z",
                "end_at": "2026-12-23T15:00:00Z",
                "all_day": False,
            },
        )
        plan4 = await mirror.preview(now=FIXED_NOW)
        assert len(plan4.conflicts) == 1
        await mirror.apply(plan4, {plan4.conflicts[0].conflict_key: "duplicate-fork"})
        assert store.load_baselines(plan4.scope)[f"item:{l1}"]["all_day"] is False
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_resume_dedup_tightens_scan_window_and_fails_closed_on_partial():
    """_find_remote_by_mirror_uuid scans [anchor-7d, max(anchor,end)+7d] and fails closed if partial=True."""
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_cal = local_svc.db.create_calendar(name="Partial Resume Cal", timezone="UTC")
        local_svc.db.create_item(
            calendar_id=local_cal.id,
            kind="event",
            title="Crash Partial Event",
            start_at="2026-12-22T10:00:00Z",
            end_at="2026-12-24T12:00:00Z",
        )
        plan = await mirror.preview(now=FIXED_NOW)

        # Crash before create_item completes (item NOT on server yet, step is in_progress)
        crashed = False

        def _fail_before_create(_req: CalendarItemCreateRequest) -> None:
            nonlocal crashed
            if not crashed:
                crashed = True
                raise RuntimeError("transient drop before server write")

        server_svc.before_create_item = _fail_before_create
        with pytest.raises(RuntimeError, match="transient drop"):
            await mirror.apply(plan)

        # Capture the exact agenda scan window used during resume
        scanned_windows: list[tuple[str, str]] = []
        orig_get_agenda = server_svc.get_agenda

        async def _recording_get_agenda(
            start_at: str,
            end_at: str,
            calendar_ids: list[int] | None = None,
            include_scheduled_tasks: bool = True,
        ) -> CalendarViewResponse:
            scanned_windows.append((start_at, end_at))
            return await orig_get_agenda(
                start_at,
                end_at,
                calendar_ids=calendar_ids,
                include_scheduled_tasks=include_scheduled_tasks,
            )

        server_svc.before_create_item = None
        server_svc.get_agenda = _recording_get_agenda  # type: ignore[method-assign]
        server_svc.partial_override = True

        # With partial=True and no match, resume MUST fail closed and NOT duplicate
        with pytest.raises(CalendarSyncError, match="partial"):
            await mirror.resume_pending_journal()
        assert server_svc.create_item_calls == 0
        assert len(scanned_windows) == 1
        assert scanned_windows[0] == ("2026-12-15T10:00:00Z", "2026-12-31T12:00:00Z")

        # Once partial clears, resume succeeds cleanly
        server_svc.partial_override = False
        resumed = await mirror.resume_pending_journal()
        assert resumed.resumed is True
        assert resumed.errors == ()
        assert server_svc.create_item_calls == 1
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


@pytest.mark.asyncio
async def test_calendar_resume_dedup_checks_trimmed_name_and_visibility():
    """Calendar crash-resume dedup trims name and requires matching visibility."""
    local_svc, server_svc, sync_repo, mirror = _make_harness()
    try:
        local_svc.db.create_calendar(
            name="  Team Cal  ",
            timezone="UTC",
            visibility="shared",
        )
        plan = await mirror.preview(now=FIXED_NOW)
        assert [op.op_kind for op in plan.operations] == ["push_calendar_create"]

        # Crash before calendar creation, then simulate a new server calendar with different visibility
        def _fail_cal(_req: CalendarCreateRequest) -> None:
            raise RuntimeError("drop during calendar create")

        server_svc.before_create_calendar = _fail_cal
        with pytest.raises(RuntimeError, match="drop during calendar create"):
            await mirror.apply(plan)

        # Unrelated calendar created with same trimmed name but visibility="private" must NOT be adopted
        wrong_vis = server_svc.db.create_calendar(
            name="Team Cal",
            timezone="UTC",
            visibility="private",
        )
        # Matching calendar created with trimmed name and matching visibility="shared" MUST be adopted
        right_vis = server_svc.db.create_calendar(
            name="Team Cal",
            timezone="UTC",
            visibility="shared",
        )

        server_svc.before_create_calendar = None
        resumed = await mirror.resume_pending_journal()
        assert resumed.resumed is True
        assert resumed.errors == ()

        store = CalendarMirrorStore(sync_repo)
        l2r, _ = store.load_identity_maps(plan.scope)
        mapped_remote_cal = next(iter(l2r["calendar"].values()))
        assert mapped_remote_cal == right_vis.id
        assert mapped_remote_cal != wrong_vis.id
    finally:
        _close_harness(local_svc, server_svc, sync_repo)


def test_secret_redaction_covers_x_api_key_and_basic_auth():
    """_redact_error redacts X-API-KEY / x-api-key and Basic auth credentials."""
    from tldw_chatbook.Calendar_Interop.calendar_mirror_service import _redact_error

    err1 = RuntimeError("Header X-API-KEY: super-secret-key-99 failed")
    red1 = _redact_error(err1)
    assert "super-secret-key-99" not in red1
    assert "[REDACTED]" in red1

    err2 = RuntimeError("Authorization: Basic dXNlcjpwYXNzMTIz rejected")
    red2 = _redact_error(err2)
    assert "dXNlcjpwYXNzMTIz" not in red2
    assert "[REDACTED]" in red2

    err3 = RuntimeError("query x-api-key=another-secret-val")
    red3 = _redact_error(err3)
    assert "another-secret-val" not in red3
    assert "[REDACTED]" in red3
