"""SQLite coverage for the local Watchlists OPML boundary."""

import xml.etree.ElementTree as ET
from unittest.mock import AsyncMock

import pytest

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Subscriptions.local_watchlists_service import LocalWatchlistsService
from tldw_chatbook.Subscriptions.watchlist_opml_service import WatchlistOpmlService
from tldw_chatbook.Subscriptions.watchlist_scope_service import WatchlistScopeService

pytestmark = pytest.mark.bootstrap_profile


def scope_for(db):
    return WatchlistScopeService(
        local_service=LocalWatchlistsService(db_factory=lambda: db),
        server_service=None,
    )


@pytest.mark.asyncio
async def test_local_source_types_survive_export_and_choose_web_page_check(
    tmp_path, monkeypatch
):
    origin = SubscriptionsDB(str(tmp_path / "source.db"), client_id="test")
    restored = SubscriptionsDB(str(tmp_path / "restored.db"), client_id="test")
    try:
        source, target = scope_for(origin), scope_for(restored)
        for kind in ("rss", "atom", "url"):
            await source.local_service.create_source(
                {
                    "name": kind,
                    "source_type": kind,
                    "url": f"https://example.test/{kind}",
                }
            )
        result = await target.import_opml(xml_text=await source.export_opml())
        assert result["created"] == 3
        types = dict(restored.conn.execute("SELECT name, type FROM subscriptions"))
        assert types == {"rss": "rss", "atom": "atom", "url": "url"}
        check = AsyncMock(side_effect=RuntimeError("reached Web page checker"))
        monkeypatch.setattr(target.local_service, "_check_url_guarded", check)
        row = restored.conn.execute(
            "SELECT * FROM subscriptions WHERE name='url'"
        ).fetchone()
        with pytest.raises(RuntimeError, match="reached Web page checker"):
            await target.local_service._default_run_executor(dict(row), restored)
        check.assert_awaited_once()
    finally:
        origin.close()
        restored.close()


@pytest.mark.parametrize(
    "source_type, expected", [("site", "site"), ("forum", "forum"), ("foreign", "rss")]
)
def test_external_opml_types_keep_their_existing_fallback(source_type, expected):
    document = f'<opml><body><outline type="{source_type}" xmlUrl="https://example.test"/></body></opml>'
    assert WatchlistOpmlService().parse(document)[0]["source_type"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [25, 10_001])
async def test_export_includes_every_folder_and_member_with_bounded_sql(size):
    db = SubscriptionsDB(":memory:", client_id="test")
    try:
        with db.transaction() as conn:
            conn.executemany(
                "INSERT INTO watchlists(name) VALUES (?)",
                ((f"Folder {i:05}",) for i in range(size)),
            )
        last = db.add_subscription(
            name="Last", type="atom", source="https://example.test/final"
        )
        shared = db.add_subscription(
            name="Shared", type="rss", source="https://example.test/shared"
        )
        db.add_subscription(
            name="Unassigned", type="url", source="https://example.test/loose"
        )
        with db.transaction() as conn:
            conn.executemany(
                "INSERT INTO watchlist_sources(watchlist_id,subscription_id) VALUES (?,?)",
                [(size, last), (1, shared), (size, shared)],
            )
        reads = []
        db.conn.set_trace_callback(
            lambda sql: (
                reads.append(sql) if sql.lstrip().upper().startswith("SELECT") else None
            )
        )
        document = await scope_for(db).export_opml()
        db.conn.set_trace_callback(None)
        roots = list(ET.fromstring(document).find("body"))
        assert [row.get("text") for row in roots] == [
            *(f"Folder {i:05}" for i in range(size)),
            "Unassigned",
        ]
        assert [row.get("text") for row in roots[0]] == ["Shared"]
        assert [row.get("text") for row in roots[-2]] == ["Last", "Shared"]
        assert 0 < len(reads) <= 4
    finally:
        db.close()
