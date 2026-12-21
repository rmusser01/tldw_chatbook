"""Exercise Radar startup with disposable restored data and the real activation ledger."""

from Tests.Backup_Recovery.test_home_citation_retirement import _run

_SETUP = r"""
import asyncio, os, sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from Tests.network_guard import install, blocked_attempts
install()
from tldw_chatbook.Backup_Recovery import bootstrap, storage_admission as storage
from tldw_chatbook.Backup_Recovery.activation import bind_activation
from tldw_chatbook.Backup_Recovery.control_records import admission_authority, register_pending
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
selector = Path(os.environ["TLDW_CONFIG_PATH"])
data = selector.parent.parent / "data"
selector.write_text('[general]\nusers_name="test"\n')
selector.chmod(0o600)
from Tests.Subscriptions import test_radar_collection as shared
from Tests.Subscriptions.test_radar_insights import add
from tldw_chatbook.Subscriptions import radar_analysis as analysis
from tldw_chatbook.app_service_wiring import ServiceWiringMixin
from tldw_chatbook.Subscriptions.briefing_service import generate_briefing
from datetime import UTC, datetime

path = data / "live.db"
db = shared.SubscriptionsDB(path)
wid = shared.WatchlistBundleService(db).create("Lab")["id"]
sid = shared.radar.save_watch(db, "Agents", shared.RadarProfile(query="agents"),
                             watchlist_id=wid, frequency=3600)
"""

_RESTORE = r"""
root = bootstrap.default_bootstrap_root()
startup = storage._startups.pop((os.getpid(), str(root)), None)
if startup: startup.close()
authority = admission_authority(root)
authority.register("profile", (selector.parent, data))
control = selector.parent.parent / "operation"
control.mkdir(mode=0o700)
register_pending(root, "restore", ("profile",), control, (selector,))
with authority.maintenance(("profile",), 2) as session:
    live = sqlite3.connect(path)
    backup.backup(live)
    live.close()
    backup.close()
    bind_activation(root, "restore", selector, "generation", ("config","db.subscriptions"), session=session)
(root / ("pending-" + bootstrap._key("restore") + ".json")).unlink()
db = shared.SubscriptionsDB(path)
recovery = RecoveryService(control)
"""

_SCRIPT = (
    _SETUP
    + r"""
add(db, sid, "Memory", 1, abstract="Evidence")
analysis.AnalysisQueue(db, policy=Mock()).enable(sid, "local", "m", tokens=5000, usd=1)
backup = sqlite3.connect(data / "snapshot.db")
db.conn.backup(backup)
db.close()
calls = []
route = SimpleNamespace(ready=True, endpoint="local", model="m")
def chat(**kwargs):
    calls.append("analysis")
    return "{}"
async def fetch(profile, provider, window):
    calls.append(provider)
    return shared.ProviderPage(provider, "agents", "complete", (), 0)
shared.radar.fetch_page = fetch
def queue(*args, **kwargs):
    return original(*args, **kwargs, route=lambda:route, chat=chat,
        pricing=lambda *_: SimpleNamespace(input_per_mtok=1, output_per_mtok=1))
original = analysis.AnalysisQueue
analysis.AnalysisQueue = queue
async def tick(db):
    app = SimpleNamespace(subscriptions_db=db, service_policy_enforcer=Mock(),
                          run_worker=lambda task, **_:asyncio.create_task(task))
    ServiceWiringMixin._tick_radar_analysis(app)
    await app._radar_analysis_worker
    service = shared.LocalWatchlistsService(db_factory=lambda:db, radar_policy=Mock())
    job = shared.WatchlistProjection(db).list_jobs()[0]
    await shared.WatchlistCheckHandler(db, watchlists_service=service).handle({"id":job.id})
    assert len(db.get_reader_items_page(watchlist_id=wid).items) == 1

db = shared.SubscriptionsDB(path)
asyncio.run(tick(db))
assert sorted(calls) == ["analysis", "arxiv", "openalex"], calls
db.close()
calls.clear()
"""
    + _RESTORE
    + r"""
asyncio.run(tick(db))
assert calls == [], calls
assert db.conn.execute("SELECT status FROM radar_jobs").fetchone()[0] == "pending"
assert not db.conn.execute("SELECT * FROM radar_usage").fetchall()
recovery.approve_config("generation")
asyncio.run(tick(db))
assert calls == [], calls
asyncio.run(generate_briefing(db, wid, chat=chat, provider="local_llm", model="m",
                             now=datetime(2026,9,2,tzinfo=UTC)))
assert calls == [], calls
try:
    recovery.approve_subscriptions("old")
except ValueError:
    pass
else:
    raise AssertionError("stale generation approved")
route.model = "other"
recovery.approve_subscriptions("generation")
asyncio.run(tick(db))
assert sorted(calls) == ["arxiv", "openalex"], calls
route.model = "m"
queue(db, policy=Mock()).retry(sid)
asyncio.run(tick(db))
assert calls.count("analysis") == 1, calls
calls.clear()
job = shared.WatchlistProjection(db).list_jobs()[0]
add(db, sid, "Another", 2, abstract="Pending when revoked")
queue(db, policy=Mock()).enable(sid, "local", "m", tokens=5000, usd=1)
assert db.conn.execute("SELECT 1 FROM radar_jobs WHERE status='pending'").fetchone()
saved = shared.RadarStore(db).get(sid)
shared.RadarStore(db).edit(sid, saved.revision, saved.profile, paused=True, frequency=3600)
assert not shared.RadarStore(db).authorized(sid)
service = shared.LocalWatchlistsService(db_factory=lambda:db, radar_policy=Mock())
asyncio.run(shared.WatchlistCheckHandler(db, watchlists_service=service).handle({"id":job.id}))
asyncio.run(queue(db, policy=Mock()).step())
assert calls == [] and not blocked_attempts()
db.close()
recovery.close()
print("retired and reopened")
"""
)


def test_radar_restore_requires_current_local_review(tmp_path):
    _run(tmp_path, "radar", "restore", script=_SCRIPT, timeout=120)


_EVENTS = (
    _SETUP
    + r"""
from Tests.Subscriptions.test_briefing_selection import _add_item, _new_source

now = datetime(2026,12,10,tzinfo=UTC)
shared.radar.now_utc = lambda: now
row = dict(shared.PAPER,id="https://openalex.org/W1")
async def fetch(profile, provider, window):
    rows = (row,) if provider == "openalex" else ()
    return shared.ProviderPage(provider, "agents", "complete", rows, len(rows))
shared.radar.fetch_page = fetch
service = shared.LocalWatchlistsService(db_factory=lambda:db, radar_policy=Mock())
def publish(chat):
    return asyncio.run(generate_briefing(db,wid,chat=chat,provider="local_llm",model="m",now=now))

asyncio.run(shared.check(service,sid))
assert publish(Mock(return_value="Original [item 1]"))["status"] == "complete"
row.update(abstract="Changed evidence")
asyncio.run(shared.check(service,sid))
change = db.conn.execute("SELECT change_item FROM radar_evidence WHERE change_item IS NOT NULL").fetchone()[0]
row.update(retracted=True)
asyncio.run(shared.check(service,sid))
notice = db.conn.execute("SELECT item_id FROM radar_events WHERE kind='retraction'").fetchone()[0]
rss = _add_item(db, _new_source(db,wid,"news"), "News", now.isoformat())
db.set_watchlist_briefing_settings(wid, selection_mode="curated")
backup = sqlite3.connect(data / "snapshot.db")
db.conn.backup(backup)
db.close()
"""
    + _RESTORE
    + r"""
chat = Mock(return_value=f"Revision [item {change}]")
db.set_item_briefing_queued(change, True)
assert publish(chat)["status"] == "failed"
recovery.approve_config("generation")
for selection in ((change,), (notice,), (rss,notice)):
    for key in (change,notice,rss):
        db.set_item_briefing_queued(key,key in selection)
    assert publish(chat)["status"] == "failed"
    assert db.latest_completed_watermark(wid) == 1
chat.assert_not_called()
db.set_item_briefing_queued(notice, False)
assert publish(Mock(return_value=f"News [item {rss}]"))["status"] == "complete"
db.set_watchlist_briefing_settings(wid, selection_mode="auto")
assert publish(chat)["status"] == "failed"
assert db.latest_completed_watermark(wid) == 1
chat.assert_not_called()
recovery.approve_subscriptions("generation")
result = publish(chat)
chat.assert_called_once()
assert result["status"] == "complete"
body = result["body_markdown"]
assert "Research evidence" in body and "openalex" in body and "retraction" in body
assert f"[item {change}]" in body and f"[item {notice}]" in body
assert db.latest_completed_watermark(wid) == rss
assert not blocked_attempts()
db.close()
recovery.close()
print("retired and reopened")
"""
)


def test_restored_event_briefings_require_both_reviews(tmp_path):
    _run(tmp_path, "radar", "restore", script=_EVENTS, timeout=120)
