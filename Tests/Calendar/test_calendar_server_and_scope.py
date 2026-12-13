"""Tests for TLDWAPIClient calendar mixin, ServerCalendarService, runtime_policy, and CalendarScopeService."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from Tests.Calendar.fixtures.pr3019_responses import (
    CALENDAR_ITEM_RESPONSE,
    CALENDAR_REMINDER_RESPONSE,
    CALENDAR_RESPONSE,
    CALENDAR_VIEW_RESPONSE,
    EXTERNAL_ACCOUNT_RESPONSE,
    EXTERNAL_BINDING_RESPONSE,
    SYNC_EVENT_RESPONSE,
)
from tldw_chatbook.Calendar_Interop import (
    CalendarBackend,
    CalendarScopeService,
    LocalCalendarService,
    ServerCalendarService,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarError,
    CalendarItemNotFound,
    CalendarNotFound,
    CalendarPermissionDenied,
    CalendarRateLimitError,
    CalendarReadOnlyError,
    CalendarRouteDisabledError,
    CalendarSyncError,
    CalendarValidationError,
)
from tldw_chatbook.runtime_policy.domain_edge_contracts import get_domain_edge_contract
from tldw_chatbook.runtime_policy.enforcement import ServicePolicyEnforcer
from tldw_chatbook.runtime_policy.registry import FULL_AUDITED_CAPABILITY_IDS
from tldw_chatbook.runtime_policy.types import PolicyDeniedError, RuntimeSourceState
from tldw_chatbook.runtime_policy.unsupported_capabilities import (
    validate_unsupported_capability_report,
)
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationCreateRequest,
    CalendarCreateRequest,
    CalendarItemCopyRequest,
    CalendarItemCreateRequest,
    CalendarItemUpdateRequest,
    CalendarLinkCreateRequest,
    CalendarLocalTagsUpdateRequest,
    CalendarMembershipCreateRequest,
    CalendarReminderCreateRequest,
    ExternalCalendarAccountCreateRequest,
    ExternalCalendarBindingCreateRequest,
    ExternalCalendarBindingUpdateRequest,
)
from tldw_chatbook.tldw_api.client import TLDWAPIClient
from tldw_chatbook.tldw_api.exceptions import APIRequestError


def _make_client(handler) -> TLDWAPIClient:
    transport = httpx.MockTransport(handler)
    client = TLDWAPIClient(base_url="https://example.test", token="secret-key")
    client._client = httpx.AsyncClient(
        base_url="https://example.test",
        transport=transport,
        headers={"X-API-KEY": "secret-key"},
    )
    return client


@pytest.mark.asyncio
async def test_agenda_passes_repeated_calendar_ids_and_parses_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["params"] = list(request.url.params.multi_items())
        return httpx.Response(200, json=CALENDAR_VIEW_RESPONSE)

    client = _make_client(handler)
    try:
        view = await client.get_calendar_agenda(
            start_at="2026-12-07T00:00:00Z",
            end_at="2026-12-14T00:00:00Z",
            calendar_ids=[1, 2],
            include_scheduled_tasks=True,
        )
        assert seen["path"] == "/api/v1/calendar/views/agenda"
        assert ("calendar_ids", "1") in seen["params"]
        assert ("calendar_ids", "2") in seen["params"]
        assert view.partial is True and len(view.items) == 3
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_server_service_distinguishes_disabled_route_vs_not_found_and_maps_codes():
    async def run_with(status_code: int, payload: dict, op: str, *args):
        client = _make_client(lambda _req: httpx.Response(status_code, json=payload))
        try:
            svc = ServerCalendarService(client=client)
            return await getattr(svc, op)(*args)
        finally:
            await client.close()

    for root_op, args in (
        ("list_calendars", ()),
        ("get_agenda", ("2026-12-07T00:00:00Z", "2026-12-14T00:00:00Z")),
        ("get_week", ("2026-12-07",)),
        ("list_external_calendar_accounts", ()),
    ):
        with pytest.raises(CalendarRouteDisabledError):
            await run_with(404, {"detail": "Not Found"}, root_op, *args)

    with pytest.raises(CalendarItemNotFound):
        await run_with(
            404,
            {"detail": {"code": "calendar_not_found", "message": "Calendar item not found: 99"}},
            "delete_item",
            99,
        )

    with pytest.raises(CalendarNotFound):
        await run_with(
            404,
            {"detail": {"code": "calendar_not_found", "message": "Calendar not found: 99"}},
            "list_memberships",
            99,
        )

    with pytest.raises(CalendarNotFound):
        await run_with(
            404,
            {"detail": {"code": "calendar_not_found", "message": "Calendar not found: 999"}},
            "copy_item",
            10,
            {"target_calendar_id": 999},
        )

    with pytest.raises(CalendarReadOnlyError):
        await run_with(
            409,
            {"detail": {"code": "item_read_only", "message": "Provider item is read-only"}},
            "delete_item",
            20,
        )

    with pytest.raises(CalendarPermissionDenied):
        await run_with(
            403,
            {"detail": {"code": "calendar_permission_denied", "message": "Forbidden"}},
            "list_calendars",
        )

    with pytest.raises(CalendarPermissionDenied):
        await run_with(403, {"detail": "Not enough permissions"}, "list_calendars")

    with pytest.raises(CalendarValidationError):
        await run_with(
            400,
            {"detail": {"code": "calendar_validation_error", "message": "Window exceeds 370 days"}},
            "get_agenda",
            "2026-01-01T00:00:00Z",
            "2027-06-01T00:00:00Z",
        )

    with pytest.raises(CalendarValidationError):
        await run_with(
            422,
            {"detail": [{"loc": ["body", "title"], "msg": "Field required", "type": "missing"}]},
            "create_calendar",
            {"name": "Work"},
        )

    with pytest.raises(CalendarRateLimitError):
        await run_with(429, {"detail": "Rate limit exceeded"}, "list_calendars")


@pytest.mark.asyncio
async def test_scope_service_resolves_active_source_and_advertises_local_capabilities(tmp_path):
    assert "calendar_core" in FULL_AUDITED_CAPABILITY_IDS
    assert "calendar_external_sync" in FULL_AUDITED_CAPABILITY_IDS
    assert get_domain_edge_contract("calendar").authority == "local_and_server"

    local = LocalCalendarService(db_path=tmp_path / "scope.db")
    try:
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        cals = await scope.list_calendars()
        assert cals.total == 0
        caps = scope.get_capabilities(mode=CalendarBackend.LOCAL)
        assert validate_unsupported_capability_report(caps) == caps
        by_id = {c["operation_id"]: c for c in caps}
        assert by_id["calendar.external_sync.local"]["reason_code"] == "server_required"
        assert by_id["calendar.memberships.local"]["reason_code"] == "not_implemented_locally"

        default_scope = CalendarScopeService(local_service=local, server_service=None)
        assert (await default_scope.list_calendars()).total == 0
    finally:
        local.close()


@pytest.mark.asyncio
async def test_all_external_sync_and_reminder_routes_exist_on_client():
    routes = {
        ("GET", "/api/v1/calendar/calendars"): {"items": [CALENDAR_RESPONSE], "total": 1},
        ("POST", "/api/v1/calendar/calendars"): CALENDAR_RESPONSE,
        ("POST", "/api/v1/calendar/items"): CALENDAR_ITEM_RESPONSE,
        ("POST", "/api/v1/calendar/reminders"): CALENDAR_REMINDER_RESPONSE,
        ("GET", "/api/v1/calendar/external/accounts"): {"items": [EXTERNAL_ACCOUNT_RESPONSE], "total": 1},
        ("POST", "/api/v1/calendar/external/accounts/4/verify"): {"account_id": 4, "verified": True, "status": "active", "error": None},
        ("POST", "/api/v1/calendar/external/accounts/4/discover"): {"items": [{"remote_calendar_id": "r1", "remote_display_name": "Default", "provider_capabilities": {}}]},
        ("GET", "/api/v1/calendar/external/accounts/4/bindings"): {"items": [EXTERNAL_BINDING_RESPONSE], "total": 1},
        ("GET", "/api/v1/calendar/external/bindings/8/sync-status"): EXTERNAL_BINDING_RESPONSE,
        ("GET", "/api/v1/calendar/external/bindings/8/sync-events"): {"items": [SYNC_EVENT_RESPONSE], "total": 1},
        ("POST", "/api/v1/calendar/external/bindings/8/sync"): {"binding_id": 8, "queued": True, "status": "queued", "job_id": 42, "idempotency_key": "k"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        key = (request.method, request.url.path)
        assert key in routes, f"Unexpected route {key}"
        return httpx.Response(200, json=routes[key])

    client = _make_client(handler)
    try:
        assert (await client.list_calendars()).total == 1
        assert (await client.list_external_calendar_accounts()).total == 1
        assert (await client.verify_external_calendar_account(4)).verified is True
        assert len((await client.discover_external_calendars(4)).items) == 1
        assert (await client.list_external_calendar_bindings(4)).total == 1
        assert (await client.get_external_calendar_binding_sync_status(8)).id == 8
        assert (await client.list_external_calendar_binding_sync_events(8)).total == 1
        assert (await client.trigger_external_calendar_sync(8)).queued is True
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_all_33_client_endpoints_and_patch_unset_semantics():
    recorded: list[tuple[str, str, list[tuple[str, str]], dict | None]] = []

    membership_resp = {
        "id": 2,
        "calendar_id": 1,
        "principal_type": "user",
        "principal_id": "user/alice",
        "role": "editor",
        "created_at": "2026-12-01T10:00:00+00:00",
        "updated_at": "2026-12-01T10:00:00+00:00",
    }
    annotation_resp = {
        "id": 6,
        "calendar_item_id": 10,
        "author_user_id": 7,
        "body": "Prepare deck",
        "tags": ["prep"],
        "deleted_at": None,
        "created_at": "2026-12-01T10:00:00+00:00",
        "updated_at": "2026-12-01T10:00:00+00:00",
    }
    link_resp = {
        "id": 5,
        "calendar_item_id": 10,
        "target_type": "note",
        "target_id": "note-42",
        "label": "Spec",
        "url": None,
        "metadata": {},
        "created_at": "2026-12-01T10:00:00+00:00",
        "updated_at": "2026-12-01T10:00:00+00:00",
    }

    routes = {
        ("POST", "/api/v1/calendar/calendars"): CALENDAR_RESPONSE,
        ("GET", "/api/v1/calendar/calendars"): {"items": [CALENDAR_RESPONSE], "total": 1},
        ("POST", "/api/v1/calendar/calendars/1/memberships"): membership_resp,
        ("GET", "/api/v1/calendar/calendars/1/memberships"): {"items": [membership_resp], "total": 1},
        ("DELETE", "/api/v1/calendar/calendars/1/memberships/user/user%2Falice"): {"removed": 1},
        ("POST", "/api/v1/calendar/items"): CALENDAR_ITEM_RESPONSE,
        ("PATCH", "/api/v1/calendar/items/10"): CALENDAR_ITEM_RESPONSE,
        ("DELETE", "/api/v1/calendar/items/10"): {"deleted": True},
        ("GET", "/api/v1/calendar/views/agenda"): CALENDAR_VIEW_RESPONSE,
        ("GET", "/api/v1/calendar/views/week"): CALENDAR_VIEW_RESPONSE,
        ("GET", "/api/v1/calendar/items/10/annotations"): {"items": [annotation_resp], "total": 1},
        ("POST", "/api/v1/calendar/items/10/annotations"): annotation_resp,
        ("PUT", "/api/v1/calendar/items/10/local-tags"): CALENDAR_ITEM_RESPONSE,
        ("POST", "/api/v1/calendar/items/10/links"): link_resp,
        ("GET", "/api/v1/calendar/items/10/links"): {"items": [link_resp], "total": 1},
        ("DELETE", "/api/v1/calendar/items/10/links/5"): {"removed": 1},
        ("POST", "/api/v1/calendar/items/10/copy"): CALENDAR_ITEM_RESPONSE,
        ("POST", "/api/v1/calendar/reminders"): CALENDAR_REMINDER_RESPONSE,
        ("GET", "/api/v1/calendar/external/accounts"): {"items": [EXTERNAL_ACCOUNT_RESPONSE], "total": 1},
        ("POST", "/api/v1/calendar/external/accounts"): EXTERNAL_ACCOUNT_RESPONSE,
        ("POST", "/api/v1/calendar/external/accounts/4/verify"): {"account_id": 4, "verified": True, "status": "active", "error": None},
        ("POST", "/api/v1/calendar/external/accounts/4/discover"): {"items": []},
        ("POST", "/api/v1/calendar/external/accounts/4/revoke"): {"revoked": True, "deleted": None},
        ("DELETE", "/api/v1/calendar/external/accounts/4"): {"revoked": None, "deleted": True},
        ("POST", "/api/v1/calendar/external/bindings"): EXTERNAL_BINDING_RESPONSE,
        ("GET", "/api/v1/calendar/external/accounts/4/bindings"): {"items": [EXTERNAL_BINDING_RESPONSE], "total": 1},
        ("PATCH", "/api/v1/calendar/external/bindings/8"): EXTERNAL_BINDING_RESPONSE,
        ("POST", "/api/v1/calendar/external/bindings/8/enable"): EXTERNAL_BINDING_RESPONSE,
        ("POST", "/api/v1/calendar/external/bindings/8/disable"): EXTERNAL_BINDING_RESPONSE,
        ("DELETE", "/api/v1/calendar/external/bindings/8"): {"deleted": True},
        ("GET", "/api/v1/calendar/external/bindings/8/sync-status"): EXTERNAL_BINDING_RESPONSE,
        ("GET", "/api/v1/calendar/external/bindings/8/sync-events"): {"items": [SYNC_EVENT_RESPONSE], "total": 1},
        ("POST", "/api/v1/calendar/external/bindings/8/sync"): {"binding_id": 8, "queued": True, "status": "queued", "job_id": 42, "idempotency_key": "k"},
    }
    assert len(routes) == 33

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        raw_path = request.url.raw_path.split(b"?", 1)[0].decode("ascii")
        recorded.append((request.method, raw_path, list(request.url.params.multi_items()), body))
        key = (request.method, raw_path)
        assert key in routes, f"Unexpected route {key}"
        return httpx.Response(200, json=routes[key])

    client = _make_client(handler)
    try:
        assert (await client.create_calendar(CalendarCreateRequest(name="Personal"))).id == 1
        assert (await client.list_calendars()).total == 1
        assert (
            await client.add_calendar_membership(
                1, CalendarMembershipCreateRequest(principal_type="user", principal_id="user/alice", role="editor")
            )
        ).id == 2
        assert (await client.list_calendar_memberships(1)).total == 1
        assert (await client.remove_calendar_membership(1, "user", "user/alice")).removed == 1

        assert (
            await client.create_calendar_item(
                CalendarItemCreateRequest(
                    calendar_id=1, kind="event", title="Sync", start_at="2026-12-08T17:00:00Z"
                )
            )
        ).id == 10
        assert (
            await client.update_calendar_item(
                10, CalendarItemUpdateRequest(title="Renamed", end_at=None)
            )
        ).id == 10
        assert (await client.delete_calendar_item(10)).deleted is True
        assert (
            await client.get_calendar_agenda(
                "2026-12-07T00:00:00Z", "2026-12-14T00:00:00Z", calendar_ids=[1, 3]
            )
        ).partial is True
        assert (
            await client.get_calendar_week("2026-12-07", timezone="America/Los_Angeles", calendar_ids=[1, 3])
        ).partial is True

        assert (await client.list_calendar_annotations(10)).total == 1
        assert (
            await client.create_calendar_annotation(10, CalendarAnnotationCreateRequest(body="Prepare deck", tags=["prep"]))
        ).id == 6
        assert (
            await client.update_calendar_local_tags(10, CalendarLocalTagsUpdateRequest(tags=["focus"]))
        ).id == 10
        assert (
            await client.create_calendar_link(10, CalendarLinkCreateRequest(target_type="note", target_id="note-42"))
        ).id == 5
        assert (await client.list_calendar_links(10)).total == 1
        assert (await client.delete_calendar_link(10, 5)).removed == 1
        assert (await client.copy_calendar_item(10, CalendarItemCopyRequest(title="Copy"))).id == 10
        assert (
            await client.create_calendar_reminder(
                CalendarReminderCreateRequest(
                    calendar_item_id=10,
                    title="Heads up",
                    schedule_kind="one_time",
                    run_at="2026-12-08T16:45:00Z",
                )
            )
        ).calendar_item_id == 10

        assert (await client.list_external_calendar_accounts()).total == 1
        assert (
            await client.create_external_calendar_account(
                ExternalCalendarAccountCreateRequest(
                    provider="caldav",
                    display_name="Fastmail",
                    server_url="https://caldav.fastmail.com/dav/",
                )
            )
        ).id == 4
        assert (await client.verify_external_calendar_account(4)).verified is True
        assert (await client.discover_external_calendars(4)).items == []
        assert (await client.revoke_external_calendar_account(4)).revoked is True
        assert (await client.delete_external_calendar_account(4)).deleted is True

        assert (
            await client.create_external_calendar_binding(
                ExternalCalendarBindingCreateRequest(
                    account_id=4, calendar_id=1, remote_calendar_id="remote-1"
                )
            )
        ).id == 8
        assert (await client.list_external_calendar_bindings(4)).total == 1
        assert (
            await client.update_external_calendar_binding(
                8, ExternalCalendarBindingUpdateRequest(sync_interval_minutes=None)
            )
        ).id == 8
        assert (await client.enable_external_calendar_binding(8)).id == 8
        assert (await client.disable_external_calendar_binding(8)).id == 8
        assert (await client.delete_external_calendar_binding(8)).deleted is True
        assert (await client.get_external_calendar_binding_sync_status(8)).id == 8
        assert (await client.list_external_calendar_binding_sync_events(8)).total == 1
        assert (await client.trigger_external_calendar_sync(8)).queued is True

        assert len(recorded) == 33
        patch_item = next(r for r in recorded if r[0] == "PATCH" and r[1] == "/api/v1/calendar/items/10")
        assert patch_item[3] == {"title": "Renamed", "end_at": None}
        patch_binding = next(r for r in recorded if r[0] == "PATCH" and r[1] == "/api/v1/calendar/external/bindings/8")
        assert patch_binding[3] == {"sync_interval_minutes": None}
        week_call = next(r for r in recorded if r[1] == "/api/v1/calendar/views/week")
        assert ("calendar_ids", "1") in week_call[2]
        assert ("calendar_ids", "3") in week_call[2]
        assert ("timezone", "America/Los_Angeles") in week_call[2]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_calendar_client_rejects_unsafe_path_params_before_sending():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"removed": 1})

    client = _make_client(handler)
    try:
        for bad_id in (0, -1, True, "1/../admin", "1?admin=1"):
            with pytest.raises(APIRequestError):
                await client.delete_calendar_item(bad_id)  # type: ignore[arg-type]

        for bad_seg in ("", "   ", "..", ".", "bad\x00id"):
            with pytest.raises(APIRequestError):
                await client.remove_calendar_membership(1, "user", bad_seg)

        assert seen == []
    finally:
        await client.close()


def test_importing_tldw_api_client_does_not_eagerly_load_calendar_schemas(tmp_path):
    code = (
        "import sys\n"
        "from tldw_chatbook.tldw_api.client import TLDWAPIClient\n"
        "assert 'tldw_chatbook.tldw_api.calendar_schemas' not in sys.modules, "
        "'calendar_schemas was eagerly imported by TLDWAPIClient'\n"
        "print('CLIENT_LAZY_CALENDAR_OK')\n"
    )
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env.update(HOME=str(tmp_path), PYTHONPATH=str(repo_root))
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=repo_root,
        env=env,
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert "CLIENT_LAZY_CALENDAR_OK" in result.stdout


@pytest.mark.asyncio
async def test_scope_service_server_routing_policy_and_health_probe_no_negative_cache(tmp_path):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(404, json={"detail": "Not Found"})
        if request.method == "GET" and request.url.path == "/api/v1/calendar/calendars":
            return httpx.Response(200, json={"items": [CALENDAR_RESPONSE], "total": 1})
        if request.method == "GET" and request.url.path == "/api/v1/calendar/external/accounts":
            return httpx.Response(200, json={"items": [EXTERNAL_ACCOUNT_RESPONSE], "total": 1})
        return httpx.Response(404, json={"detail": "Not Found"})

    client = _make_client(handler)
    local = LocalCalendarService(db_path=tmp_path / "hybrid.db")
    active = "server"
    enforcer = ServicePolicyEnforcer(
        state_provider=lambda: RuntimeSourceState(
            active_source=active,
            server_configured=True,
            server_reachability="reachable",
            server_reachability_checked_at=datetime.now(timezone.utc),
            server_auth_state="authenticated",
            server_auth_checked_at=datetime.now(timezone.utc),
        ),
    )
    try:
        server = ServerCalendarService(client=client, policy_enforcer=enforcer)
        scope = CalendarScopeService(
            local_service=local,
            server_service=server,
            policy_enforcer=enforcer,
            active_source_provider=lambda: active,
        )

        # Failed server capability probe must NEVER be cached
        first_caps = await scope.probe_server_capabilities()
        assert len(first_caps) == 1
        assert first_caps[0]["reason_code"] == "capability_missing"
        assert validate_unsupported_capability_report(first_caps) == first_caps

        # Next probe retries and succeeds once server enables /api/v1/calendar
        second_caps = await scope.probe_server_capabilities()
        assert second_caps == []
        assert scope.get_capabilities(mode="server") == []
        assert calls == 2

        # Healthy probe IS cached until invalidated
        assert await scope.probe_server_capabilities() == []
        assert calls == 2
        scope.invalidate_server_capabilities()

        # Mode=None resolves to server now
        assert (await scope.list_calendars()).total == 1
        assert (await scope.list_external_calendar_accounts()).total == 1

        # Flip active source to local: remote-only external sync denied by policy
        active = "local"
        assert (await scope.list_calendars()).total == 0
        with pytest.raises(PolicyDeniedError):
            await scope.list_external_calendar_accounts()

        # Without policy enforcer, external sync in local mode raises typed CalendarSyncError/CalendarError
        unpolicied_scope = CalendarScopeService(
            local_service=local,
            server_service=ServerCalendarService(client=client),
            active_source_provider=lambda: "local",
        )
        with pytest.raises(CalendarSyncError):
            await unpolicied_scope.list_external_calendar_accounts()
        with pytest.raises(CalendarError):
            await unpolicied_scope.add_membership(
                1, CalendarMembershipCreateRequest(principal_type="user", principal_id="1", role="viewer")
            )
    finally:
        await client.close()
        local.close()


@pytest.mark.asyncio
async def test_probe_server_capabilities_clears_positive_cache_when_forced_reprobe_fails():
    responses: list[httpx.Response | Exception] = [
        httpx.Response(200, json={"items": [CALENDAR_RESPONSE], "total": 1}),
        httpx.Response(404, json={"detail": "Not Found"}),
        httpx.Response(404, json={"detail": "Not Found"}),
        httpx.Response(403, json={"detail": {"code": "calendar_permission_denied", "message": "Forbidden"}}),
        httpx.Response(401, json={"detail": "Unauthorized"}),
        httpx.ConnectError("connection dropped"),
    ]
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        outcome = responses[calls]
        calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    client = _make_client(handler)
    try:
        scope = CalendarScopeService(
            local_service=None,
            server_service=ServerCalendarService(client=client),
            active_source_provider=lambda: "server",
        )

        # 1. Initial probe succeeds -> positive cache populated
        assert await scope.probe_server_capabilities() == []
        assert calls == 1
        assert await scope.probe_server_capabilities() == []
        assert calls == 1

        # 2. Forced re-probe fails -> MUST clear positive cache so non-forced retry re-probes
        forced_fail = await scope.probe_server_capabilities(force=True)
        assert len(forced_fail) == 1
        assert forced_fail[0]["reason_code"] == "capability_missing"
        assert calls == 2

        non_forced_after_fail = await scope.probe_server_capabilities()
        assert len(non_forced_after_fail) == 1
        assert non_forced_after_fail[0]["reason_code"] == "capability_missing"
        assert calls == 3

        # 3. Also clears cache for 403, 401, and connection failures
        for expected_reason in ("permission_denied", "auth_required", "server_unavailable"):
            scope._server_probe_cache = ()
            report = await scope.probe_server_capabilities(force=True)
            assert report[0]["reason_code"] == expected_reason
            assert scope._server_probe_cache is None
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_scope_service_local_mode_accepts_request_data_kwarg_across_payload_ops(tmp_path):
    from types import SimpleNamespace

    class _ReminderScheduler:
        async def create_reminder(self, payload, *, owner_id=None):
            return SimpleNamespace(
                id="rem-kw",
                title=payload["title"],
                body=payload.get("body"),
                enabled=True,
                next_run_at="2026-12-08T16:45:00+00:00",
                last_run_at=None,
                timezone="UTC",
                status="scheduled",
            )

    local = LocalCalendarService(
        db_path=tmp_path / "kwargs.db",
        scheduling_service_provider=lambda: _ReminderScheduler(),
    )
    server_client = _make_client(lambda _req: httpx.Response(200, json=CALENDAR_RESPONSE))
    try:
        scope = CalendarScopeService(
            local_service=local,
            server_service=ServerCalendarService(client=server_client),
            active_source_provider=lambda: "local",
        )
        cal = await scope.create_calendar(request_data={"name": "Work", "timezone": "UTC"})
        assert cal.name == "Work"

        item = await scope.create_item(
            request_data={
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Standup",
                "start_at": "2026-12-08T17:00:00Z",
            }
        )
        assert item.title == "Standup"

        updated = await scope.update_item(item.id, request_data={"title": "Renamed Standup"})
        assert updated.title == "Renamed Standup"

        tagged = await scope.update_local_tags(
            item.id, request_data={"tags": ["ops"]}, mode="local"
        )
        assert "ops" in tagged.local_tags

        note = await scope.create_annotation(item.id, request_data={"body": "Notes"})
        assert note.body == "Notes"

        link = await scope.create_link(
            item.id, request_data={"target_type": "note", "target_id": "n-1"}
        )
        assert link.target_id == "n-1"

        copied = await scope.copy_item(item.id, request_data={"title": "Copy"})
        assert copied.title == "Copy"

        reminder = await scope.create_reminder(
            request_data={
                "calendar_item_id": item.id,
                "title": "Ping",
                "schedule_kind": "one_time",
                "run_at": "2026-12-08T16:45:00Z",
            }
        )
        assert reminder.calendar_item_id == item.id

        with pytest.raises(CalendarValidationError):
            await scope.create_calendar(
                payload={"name": "A"},
                request_data={"name": "B"},
            )
        with pytest.raises(CalendarValidationError):
            await scope.create_calendar(
                payload={"name": "A"},
                request_data={"name": "B"},
                mode="server",
            )
    finally:
        await server_client.close()
        local.close()
