"""Radar retries, date coverage and durable local evidence."""

import json
import re
from contextlib import closing
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from Tests.Subscriptions import test_radar_collection as shared
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.research_radar import RadarStore
from tldw_chatbook.Research_Interop import academic_providers as api
from tldw_chatbook.Research_Interop.radar import ProviderPage, RadarProfile
from tldw_chatbook.Subscriptions import radar_briefing, radar_collection as radar

setup = shared.setup
pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def configure(db, sid, **kwargs):
    store = RadarStore(db)
    profile = RadarProfile(query="agents", limit=1, **kwargs)
    store.edit(sid, store.get(sid).revision, profile, frequency=3600, paused=False)
    return profile


async def test_expired_offset_replays_once_then_stops_at_limit(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    configure(db, sid, providers=("openalex",))
    dispatcher = service.notification_dispatcher = Mock()
    await service.create_alert_rule(
        name="New",
        condition_type="items_above",
        condition_value={"threshold": 0},
        source_id=sid,
    )
    calls = []

    def request(self, method, url, **kwargs):
        params = kwargs["params"]
        calls.append((params["page"], params["filter"]))
        if params["page"] == 2:
            return SimpleNamespace(status_code=410, headers={})
        return SimpleNamespace(
            status_code=200,
            text=json.dumps(
                {
                    "meta": {"count": 2},
                    "results": [{"id": "https://openalex.org/W1", "title": "Paper"}],
                }
            ),
        )

    monkeypatch.setattr(api.httpx.Client, "request", request)
    await shared.check(service, sid)
    expired = await shared.check(service, sid)
    assert expired["stats"]["radar"]["openalex"]["state"] == "expired"
    clock[0] += timedelta(days=3)
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        reopened = shared.LocalWatchlistsService(
            db_factory=lambda: restored,
            radar_policy=Mock(),
            notification_dispatcher=dispatcher,
        )
        await shared.check(reopened, sid)
        limit = await shared.check(reopened, sid)
        assert "narrow" in radar.run_detail(limit["stats"]).lower()
        assert limit["stats"]["radar"]["openalex"]["through"] is None
        await shared.check(reopened, sid)
        assert [page for page, _ in calls] == [1, 2, 1, 2]
        assert len({value for _, value in calls}) == 1
        assert dispatcher.dispatch.call_count == 1
        assert len(restored.get_reader_items_page(watchlist_id=wid).items) == 1


@pytest.mark.parametrize("hint", ["7200", "Thu, 10 Dec 2026 02:00:00 GMT"])
async def test_retry_hints_and_transient_backoff_survive_restart(
    setup, monkeypatch, hint
):
    db, service, sid, _, clock = setup
    calls = []

    def request(self, method, url, **kwargs):
        if "arxiv" in url:
            return SimpleNamespace(
                status_code=200,
                text='<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"><opensearch:totalResults>0</opensearch:totalResults></feed>',
            )
        calls.append(clock[0])
        return SimpleNamespace(
            status_code=429 if len(calls) == 1 else 503,
            headers={"Retry-After": hint if len(calls) == 1 else "private"},
        )

    monkeypatch.setattr(api.httpx.Client, "request", request)
    result = await shared.check(service, sid)
    assert "2026-12-10T02:00:00" in radar.run_detail(result["stats"])
    with closing(SubscriptionsDB(db.db_path_str)) as restored:
        reopened = shared.LocalWatchlistsService(
            db_factory=lambda: restored, radar_policy=Mock()
        )
        clock[0] += timedelta(hours=1)
        await shared.check(reopened, sid)
        assert len(calls) == 1
        clock[0] += timedelta(hours=1)
        again = await shared.check(reopened, sid)
        retry = again["stats"]["radar"]["openalex"]["retry"]
        assert retry and "private" not in str(again)
        await shared.check(reopened, sid)
        assert len(calls) == 2
        clock[0] += timedelta(days=1)
        last = await shared.check(reopened, sid)
        assert last["stats"]["radar"]["arxiv"]["through"] == "2026-12-11"


async def test_overlap_date_basis_and_older_update(setup, monkeypatch):
    db, service, sid, wid, clock = setup
    assert RadarProfile(query="q").overlap_days == 1
    for bad in (-1, 31):
        with pytest.raises(ValueError):
            RadarProfile(query="q", overlap_days=bad)
    profile = configure(db, sid, providers=("crossref",), overlap_days=4)
    sent = []

    def response(*args, **kwargs):
        sent.append(kwargs["params"]["filter"])
        items = (
            []
            if len(sent) == 1
            else [
                {
                    "DOI": "10.1234/old",
                    "title": ["Revised"],
                    "issued": {"date-parts": [[2019, 1, 1]]},
                    "deposited": {"date-time": "2026-12-07T10:00:00Z"},
                }
            ]
        )
        return SimpleNamespace(
            text=json.dumps({"message": {"items": items, "total-results": len(items)}})
        )

    monkeypatch.setattr(api, "_request_with_retries", response)
    await shared.check(service, sid)
    store = RadarStore(db)
    saved = store.get(sid)
    assert saved.profile == profile
    store.edit(sid, saved.revision, profile, frequency=7200, paused=False)
    clock[0] += timedelta(days=1)
    result = await shared.check(service, sid)
    assert sent[-1] == "from-update-date:2026-12-06,until-update-date:2026-12-11"
    detail = radar.run_detail(result["stats"]).lower()
    assert all(
        label in detail
        for label in ("checked", "first seen", "2026-12-07", "update", "2026-12-11")
    )
    configure(db, sid, providers=("crossref",), overlap_days=3)
    assert not db.conn.execute("SELECT * FROM radar_progress").fetchall()
    assert len(db.get_reader_items_page(watchlist_id=wid).items) == 1


async def test_original_match_provenance_survives_edit(setup, monkeypatch):
    db, service, sid, wid, _ = setup
    configure(
        db,
        sid,
        providers=("openalex",),
        required=("memory",),
        exclusions=("trial",),
        author="A12",
    )

    async def fetch(profile, provider, window):
        return ProviderPage(
            provider, "agents", "complete", (dict(shared.PAPER, author_ids=["A12"]),), 1
        )

    monkeypatch.setattr(radar, "fetch_page", fetch)
    first = await shared.check(service, sid)
    configure(db, sid, providers=("openalex",), required=("study",), author="A12")
    await shared.check(service, sid)

    def report():
        items = [dict(item_id=1, source_id=sid, title="Paper", content="Study")]
        radar_briefing.annotate(db, wid, items)
        return radar_briefing.finalize("Report", items, re.compile(r"\[item (\d+)\]"))

    text = report()
    assert all(
        x in text
        for x in (
            "agents",
            "memory",
            "trial",
            "A12",
            "https://example.org/a",
            "abstract",
        )
    )
    assert "study" not in text.lower()
    assert first["stats"]["items_ingested"] == 1
    with db.transaction() as conn:
        conn.execute("UPDATE subscription_items SET extracted_data=NULL")
    assert "criteria unknown" in report().lower() and "A12" not in report()


async def test_shared_copy_rejects_stale_membership_and_rolls_back(setup):
    from tldw_chatbook.Subscriptions.watchlist_bundle_service import (
        WatchlistBundleService,
    )

    db, _, sid, wid, _ = setup
    bundles = WatchlistBundleService(db)
    other = bundles.create("Other")["id"]
    bundles.add_source(other, sid)

    def copy():
        return radar.save_watch(
            db,
            "Copy",
            RadarProfile(query="new"),
            watchlist_id=other,
            frequency=7200,
            source=sid,
            revision=1,
            copy_memberships=(wid, other),
        )

    bundles.remove_source(other, sid)
    with pytest.raises(ValueError):
        copy()
    bundles.add_source(other, sid)
    with db.transaction() as conn:
        conn.execute("""CREATE TRIGGER abort_copy BEFORE INSERT ON watchlist_sources
            BEGIN SELECT RAISE(ABORT,'broken membership'); END""")
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        copy()
    assert db.conn.execute("SELECT count(*) FROM radar_profiles").fetchone()[0] == 1
    assert bundles.list_sources(other) == [sid]
    assert RadarStore(db).get(sid).revision == 1


async def test_empty_mixed_receipt_reopens_notifies_and_keeps_late_items(
    setup, monkeypatch
):
    from tldw_chatbook.Subscriptions.briefing_service import generate_briefing
    from tldw_chatbook.Subscriptions.watchlist_bundle_service import (
        WatchlistBundleService,
    )
    from tldw_chatbook.Scheduling.scheduler.handlers.briefing_handler import (
        BriefingJobHandler,
    )
    from tldw_chatbook.UI.Screens.artifacts_screen import ArtifactsScreen
    from Tests.Subscriptions.test_briefing_service import _FakeChat, _new_source

    db, service, sid, wid, clock = setup
    bundles = WatchlistBundleService(db)
    other = bundles.create("Other")["id"]
    bundles.add_source(other, sid)
    _new_source(db, wid, "news")
    chat = _FakeChat(reply="Summary [item 1]")
    db.set_watchlist_briefing_settings(wid, selection_mode="curated")

    async def generate():
        return await generate_briefing(
            db, wid, chat=chat, now=clock[0], provider="local_llm", model="test-model"
        )

    unchecked = await generate()
    assert "unchecked" in unchecked["body_markdown"]
    status = "failed"

    async def fetch(profile, provider, window):
        if status == "failed":
            return ProviderPage(provider, "secret", "failed", reason="rate_limited")
        if status == "quiet":
            return ProviderPage(provider, "secret", "complete", (), 0)
        return ProviderPage(provider, "secret", "complete", (shared.PAPER,), 1)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    run = await shared.check(service, sid)
    empty = await generate()
    assert empty["status"] == "empty" and not chat.calls and empty["error"] is None
    assert db.latest_completed_watermark(wid) is None
    with closing(SubscriptionsDB(db.db_path_str)) as reopened:
        row = reopened.get_briefing(empty["id"])
        preview = ArtifactsScreen._report_preview_renderable(
            SimpleNamespace(_previewed_report=row)
        )
        text = " ".join(map(str, preview.renderables))
        assert (
            "incomplete" in text
            and f"run {run['run_id']}" in text
            and "rate_limited" in text
        )
        dispatch = Mock()
        await BriefingJobHandler(reopened, dispatch_service=dispatch)._notify_result(
            wid, row
        )
        notice = dispatch.dispatch.call_args.kwargs
        assert "incomplete" in notice["message"] and "secret" not in str(notice)
        assert notice["severity"] == "warning"
    clock[0] += timedelta(hours=1)
    status = "quiet"
    await shared.check(service, sid)
    assert "quiet" in (await generate())["body_markdown"]
    clock[0] += timedelta(hours=2)
    assert "late" in (await generate())["body_markdown"]
    status = "arrival"
    await shared.check(service, sid)
    assert "curated" in (await generate())["body_markdown"]
    assert not chat.calls
    db.set_watchlist_briefing_settings(wid, selection_mode="auto")
    assert (await generate())["status"] == "complete"
    assert len(chat.calls) == 1 and db.latest_completed_watermark(wid) == 1
    assert db.latest_completed_watermark(other) is None


async def test_scheduled_empty_capped_receipt_keeps_legacy_default_scope(
    setup, monkeypatch
):
    import hashlib

    from Tests.Scheduling.test_briefing_handler import _task, _drain
    from tldw_chatbook.Scheduling.scheduler.handlers.briefing_handler import (
        BriefingJobHandler,
    )

    db, service, sid, wid, _ = setup
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    profile = configure(db, sid, providers=("openalex",))
    db.set_watchlist_briefing_settings(
        wid, selection_mode="curated", briefing_cadence_seconds=3600
    )

    async def fetch(*args):
        return ProviderPage("openalex", "query", "truncated", (shared.PAPER,), 2)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    run = await shared.check(service, sid)
    dispatch = Mock()
    handler = BriefingJobHandler(db, dispatch_service=dispatch)
    await handler.handle(_task(wid))
    await _drain(handler)
    row = db.list_briefings(wid)[0]
    assert row["status"] == "empty"
    body = db.get_briefing(row["id"])["body_markdown"]
    assert "openalex truncated" in body and f"run {run['run_id']}" in body
    assert dispatch.dispatch.call_args.kwargs["severity"] == "warning"
    assert db.latest_completed_watermark(wid) is None
    # The page size is not part of the scope. Its default stands in for it.
    legacy = profile.model_copy(update={"limit": 10}).model_dump_json(
        exclude={"overlap_days"}
    )
    assert (
        db.conn.execute("SELECT scope FROM radar_days").fetchone()[0]
        == hashlib.sha256(legacy.encode()).hexdigest()
    )


async def test_timeout_backoff_is_bounded(setup, monkeypatch):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("openalex",))

    def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(api.httpx.Client, "request", timeout)
    result = await shared.check(service, sid)
    w = result["stats"]["radar"]["openalex"]
    assert w["state"] == "transient"
    assert w["retry"].startswith("2026-12-10T00:01:00")
    for hint in ("private", "-2", "1.5"):
        page = ProviderPage(
            "openalex", "", "failed", reason="transient", retry_after=hint
        )
        assert radar._retry_at(page, clock[0], 8) == clock[0] + timedelta(hours=1)


async def test_retry_receipt_preserves_healthy_provider_on_same_day(setup, monkeypatch):
    db, service, sid, wid, clock = setup

    async def fetch(profile, provider, window):
        if provider == "openalex":
            return ProviderPage(provider, "", "failed", reason="rate_limited")
        return ProviderPage(provider, "", "complete", (), 0)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    await shared.check(service, sid)
    clock[0] += timedelta(minutes=5)
    await shared.check(service, sid)
    receipt = radar_briefing.empty_coverage(db, wid, "auto")
    assert "failed check" not in receipt
    assert "arxiv quiet" in receipt and "openalex rate_limited" in receipt


async def test_legacy_crossref_offset_replays_and_openalex_limit_stops_locally(
    setup, monkeypatch
):
    db, service, sid, _, clock = setup
    configure(db, sid, providers=("crossref", "openalex"))
    day = clock[0].date() - timedelta(days=3)
    with db.transaction() as conn:
        for provider, page in (("crossref", 3), ("openalex", 10001)):
            cursor = dict(
                start=day.isoformat(), end=day.isoformat(), page=page, state="truncated"
            )
            conn.execute(
                "INSERT INTO radar_progress VALUES(?,?,?)",
                (sid, provider, json.dumps(cursor)),
            )
    calls = []

    async def fetch(profile, provider, window):
        calls.append((provider, window.start, window.end, window.page))
        return ProviderPage(provider, "", "complete", (), 0)

    monkeypatch.setattr(radar, "fetch_page", fetch)
    run = await shared.check(service, sid)
    assert calls == [("crossref", day, day, 1)]
    windows = run["stats"]["radar"]
    assert windows["crossref"]["basis"] == "update"
    assert windows["openalex"]["state"] == "page_limit"
    assert windows["openalex"]["through"] is None
