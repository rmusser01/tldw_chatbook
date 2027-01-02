"""Keyboard exercise through Sources and Research Runs."""

import asyncio
from unittest.mock import Mock

import pytest
from textual.widgets import Button, Input
from Tests.UI.app_factory import _build_test_app
from Tests.Watchlists.test_watchlists_artifacts_pane import (
    _open_artifacts,
    _seed_watchlist,
)
from tldw_chatbook.DB.research_radar import RadarStore
from tldw_chatbook.Research_Interop import academic_providers
from tldw_chatbook.UI.Watchlists_Modules.radar_dialog import RadarDialog

pytestmark = [pytest.mark.ui, pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def sources(pilot, screen, sid=None):
    from tldw_chatbook.UI.Watchlists_Modules.sources_pane import SourcesPane

    screen.active_section = "sources"
    async with asyncio.timeout(15):
        while True:
            await pilot.pause(0.05)
            if not screen.query("#sources-new-radar"):
                continue
            # The initial Sources refresh can replace the focused button.
            # Let it finish before resolving a widget for keyboard input.
            await screen.app.workers.wait_for_complete()
            await pilot.pause()
            if not screen.query("#sources-new-radar"):
                continue
            pane = screen.query_one(SourcesPane)
            if sid is None:
                return
            row = next(
                (row for row in pane.sources if row.get("source_id") == sid), None
            )
            if row is None:
                continue
            pane.select_source_by_id(row["id"])
            if pane.selected_source:
                await pilot.pause()
                return


async def press(pilot, host, selector):
    button = host.screen.query_one(selector, Button)
    # Textual ignores repeated Enter during a button's active effect.
    async with asyncio.timeout(3):
        while button.has_class("-active"):
            await pilot.pause(0.02)
    assert not button.disabled
    button.focus()
    await pilot.press("enter")
    await pilot.pause()
    await host.workers.wait_for_complete()
    await pilot.pause()


async def test_keyboard_review_create_pause_and_read(monkeypatch):
    app = _build_test_app()
    wid = _seed_watchlist(app)
    app.service_policy_enforcer = Mock()
    response = Mock(
        return_value={
            "items": [{"title": "Memory Example", "id": "https://openalex.org/W1"}],
            "total_results": 1,
        }
    )
    for name in ("search_arxiv", "search_openalex"):
        monkeypatch.setattr(academic_providers, name, response)
    async with _open_artifacts(app, wid, size=(120, 36), visual=True) as (
        screen,
        pilot,
        host,
    ):
        await sources(pilot, screen)
        await press(pilot, host, "#sources-new-radar")
        assert isinstance(host.screen, RadarDialog)
        await pilot.press("escape")
        await pilot.pause()
        assert not app.subscriptions_db.conn.execute(
            "SELECT 1 FROM radar_profiles"
        ).fetchone()
        await press(pilot, host, "#sources-new-radar")
        dialog = host.screen
        dialog.query_one("#radar-query", Input).focus()
        await pilot.press(*"memory")
        row = response.return_value["items"][0]
        row["doi"] = "invalid"
        await press(pilot, host, "#radar-preview")
        message = str(dialog.query_one("#radar-results").content)
        assert "invalid_record" in message and "retry" in message.lower()
        assert "Memory Example" not in message
        assert dialog.query_one("#radar-save", Button).disabled
        assert not app.subscriptions_db.conn.execute(
            "SELECT 1 FROM radar_profiles"
        ).fetchone()
        del row["doi"]
        await press(pilot, host, "#radar-preview")
        assert "Memory Example" in str(dialog.query_one("#radar-results").content)
        dialog.query_one("#radar-exclude", Input).value = "ads"
        await pilot.pause()
        assert dialog.query_one("#radar-save", Button).disabled
        await press(pilot, host, "#radar-preview")
        await press(pilot, host, "#radar-save")
        assert host.screen is screen and screen.active_section == "items"
        db = app.subscriptions_db
        sid = db.conn.execute("SELECT source_id FROM radar_profiles").fetchone()[0]
        assert sid in app.watchlist_bundle_service.list_sources(wid)
        await sources(pilot, screen, sid)
        await press(pilot, host, "#sources-edit-radar")
        assert host.screen.query_one("#radar-query", Input).value == "memory"
        host.screen.query_one("#radar-query", Input).value = "agents"
        await pilot.pause()
        await press(pilot, host, "#radar-preview")
        await press(pilot, host, "#radar-save")
        assert RadarStore(db).get(sid).profile.query == "agents"
        await sources(pilot, screen, sid)
        await press(pilot, host, "#sources-edit-radar")
        await press(pilot, host, "#radar-pause")
        assert RadarStore(db).get(sid).paused
        assert response.call_count == 8


async def test_local_query_handoff_never_converts_server_question(tmp_path):
    from textual.app import App
    from textual.widgets import Select
    from Tests.UI.test_research_screen import FakeResearchScopeService
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.Subscriptions.watchlist_bundle_service import (
        WatchlistBundleService,
    )
    from tldw_chatbook.UI.Research_Window import ResearchWindow

    class Host(App):
        def compose(self):
            self.research_scope_service = FakeResearchScopeService()
            self.service_policy_enforcer = Mock()
            self.local_research_service = None
            self.watchlist_bundle_service = WatchlistBundleService(db)
            yield ResearchWindow(app_instance=self)

    db = SubscriptionsDB(tmp_path / "radar.db")
    app = Host()
    async with app.run_test(size=(120, 36)) as pilot:
        root = app.screen
        root.query_one("#research-query-input", Input).value = "local memory"
        await press(pilot, app, "#research-radar")
        assert app.screen.query_one("#radar-query", Input).value == "local memory"
        await pilot.press("escape")
        await pilot.pause()
        root.query_one("#research-source-select", Select).value = "server"
        await pilot.pause()
        button = root.query_one("#research-radar", Button)
        assert button.disabled
        button.press()
        await pilot.pause()
        assert app.screen is root
        assert not db.conn.execute("SELECT * FROM radar_profiles").fetchall()
    db.close()


async def test_identity_choice_requires_review_and_supported_provider(monkeypatch):
    from textual.widgets import Select
    from tldw_chatbook.Research_Interop import radar

    app = _build_test_app()
    wid = _seed_watchlist(app)
    app.service_policy_enforcer = Mock()

    async def choices(kind, name):
        return {"A1": "J Smith · East · A1", "A2": "J Smith · West · A2"}

    monkeypatch.setattr(radar, "lookup_entities", choices, raising=False)
    search = Mock(return_value={"items": [], "total_results": 0})
    for provider in ("arxiv", "openalex"):
        monkeypatch.setattr(academic_providers, "search_" + provider, search)
    async with _open_artifacts(app, wid, size=(100, 35), visual=True) as (
        screen,
        pilot,
        host,
    ):
        await sources(pilot, screen)
        await press(pilot, host, "#sources-new-radar")
        dialog = host.screen
        assert dialog.query("#radar-author-name")
        dialog.query_one("#radar-query", Input).value = "agents"
        dialog.query_one("#radar-author-name", Input).value = "J Smith"
        await press(pilot, host, "#radar-find-author")
        await press(pilot, host, "#radar-preview")
        assert dialog.query_one("#radar-save", Button).disabled
        dialog.query_one("#radar-author", Select).value = "A2"
        await pilot.pause(0.4)
        await press(pilot, host, "#radar-preview")
        assert "arxiv" in str(dialog.query_one("#radar-results").content).lower()
        search.assert_not_called()
        dialog.query_one("#radar-providers", Select).value = "openalex"
        await pilot.pause(0.4)
        await press(pilot, host, "#radar-preview")
        await press(pilot, host, "#radar-save")
        sid = app.subscriptions_db.conn.execute(
            "SELECT source_id FROM radar_profiles"
        ).fetchone()[0]
        assert RadarStore(app.subscriptions_db).get(sid).profile.author == "A2"
        from types import SimpleNamespace
        from tldw_chatbook.UI.Watchlists_Modules import radar_details

        await sources(pilot, screen, sid)
        await press(pilot, host, "#sources-edit-radar")
        assert host.screen.query_one("#radar-author", Select).value == "A2"
        await pilot.press("escape")
        await pilot.pause()
        monkeypatch.setattr(
            radar_details,
            "default_route",
            lambda: SimpleNamespace(endpoint="test", model="m", ready=True),
        )
        screen.active_section = "runs"
        async with asyncio.timeout(12):
            while not screen.query("#runs-radar"):
                await pilot.pause(0.05)
        from tldw_chatbook.UI.Watchlists_Modules.runs_pane import RunsPane

        pane = screen.query_one(RunsPane)
        await host.workers.wait_for_complete()
        pane.selected_run = {
            "source_id": sid,
            "backend": "local",
            "status": "completed",
        }
        await press(pilot, host, "#runs-radar")
        assert host.screen.query("#analysis-retry")
        assert (
            "pending" in str(host.screen.query_one("#analysis-status").content).lower()
        )

        await press(pilot, host, "#analysis-explore")
        assert host.screen.query("#explore-trends")
        await press(pilot, host, "#explore-close")
        await press(pilot, host, "#analysis-enable")

        def enabled():
            return app.subscriptions_db.conn.execute(
                "SELECT enabled FROM radar_analysis_settings WHERE source_id=?", (sid,)
            ).fetchone()[0]

        assert enabled()
        await press(pilot, host, "#analysis-revisions")
        assert enabled()
        await press(pilot, host, "#analysis-retry")
        await press(pilot, host, "#analysis-disable")
        assert not enabled()


async def test_exploration_votes_and_previews_without_changing_watch(tmp_path):
    from textual.app import App
    from textual.widgets import Static
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.Research_Interop.radar import RadarProfile
    from tldw_chatbook.UI.Watchlists_Modules import radar_details
    from Tests.Subscriptions.test_radar_insights import add

    assert hasattr(radar_details, "ExploreDialog")
    db = SubscriptionsDB(tmp_path / "browse.db")
    try:
        sid = RadarStore(db).create("Memory", RadarProfile(query="memory"))
        add(db, sid, "memory planning", 1)
        add(db, sid, "unexpected retrieval", 2)
        app = App()
        async with app.run_test(size=(110, 36)) as pilot:
            await app.push_screen(
                radar_details.ExploreDialog(db, sid, lambda: True, Mock())
            )
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            await press(pilot, app, "#explore-next")
            assert "unexpected" in str(
                app.screen.query_one("#explore-paper", Static).content
            )
            await press(pilot, app, "#explore-relevant")
            assert (
                db.conn.execute(
                    "SELECT decision FROM radar_choices WHERE item_id=2"
                ).fetchone()[0]
                == "relevant"
            )
            await press(pilot, app, "#explore-undo")
            await press(pilot, app, "#explore-seed")
            assert db.conn.execute(
                "SELECT seed FROM radar_choices WHERE item_id=2"
            ).fetchone()[0]
            assert RadarStore(db).get(sid).profile.query == "memory"
            app.screen.query_one("#explore-topics", Input).value = "planning, retrieval"
            await press(pilot, app, "#explore-trends")
            assert "incomplete" in str(
                app.screen.query_one("#trend-report", Static).content
            )
    finally:
        db.close()


async def test_card_opens_selected_item_not_a_related_notice():
    from textual.app import App
    from textual.widgets import Static
    from tldw_chatbook.Subscriptions.radar_cards import PaperCard
    from tldw_chatbook.UI.Watchlists_Modules.radar_details import HistoryDialog

    opened = Mock()
    card = PaperCard.parse(
        '{"findings":"Recall improved."}', title="Title", abstract="Recall improved."
    )
    history = [
        dict(
            provider="crossref",
            kind="retraction",
            stamp="",
            version="",
            title="Notice",
            url="https://example.org/notice",
        )
    ]
    app = App()
    async with app.run_test() as pilot:
        await app.push_screen(
            HistoryDialog(history, "", card, "https://example.org/selected"), opened
        )
        await pilot.pause()
        assert app.screen.query("#radar-warning")
        assert "Recall improved." in str(
            app.screen.query_one("#radar-card", Static).content
        )
        await press(pilot, app, "#radar-cited")
        opened.assert_called_once_with("https://example.org/selected")


async def test_shared_copy_keyboard_preview_and_history(monkeypatch, tmp_path):
    from textual.app import App
    from textual.widgets import Select
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.Subscriptions import radar_collection as radar
    from tldw_chatbook.Subscriptions.watchlist_bundle_service import (
        WatchlistBundleService,
    )
    from tldw_chatbook.Subscriptions.radar_analysis import AnalysisQueue
    from tldw_chatbook.UI.Watchlists_Modules.radar_dialog import _load
    from Tests.Subscriptions import test_radar_collection as shared
    from contextlib import closing

    with closing(SubscriptionsDB(tmp_path / "copy.db")) as db:
        service = WatchlistBundleService(db)
        originals = [service.create(name)["id"] for name in ("A", "B")]
        sid = radar.save_watch(
            db,
            "Radar",
            radar.RadarProfile(
                query="agents",
                providers=("openalex",),
                required=("memory",),
                exclusions=("trial",),
                author="A12",
            ),
            watchlist_id=originals[0],
            frequency=7200,
        )
        service.add_source(originals[1], sid)
        dest = service.create("Third")["id"]
        papers = [
            dict(shared.PAPER, author_ids=["A12"]),
            dict(shared.PAPER, id="2", title="Memory trial", author_ids=["A12"]),
        ]
        monkeypatch.setattr(
            academic_providers,
            "search_openalex",
            lambda **_: dict(items=papers, total_results=2),
        )
        engine = shared.LocalWatchlistsService(
            db_factory=lambda: db, radar_policy=Mock()
        )
        await shared.check(engine, sid)
        AnalysisQueue(db, policy=Mock()).enable(sid, "local", "m", tokens=5000, usd=1)
        with db.transaction() as conn:
            conn.execute("INSERT INTO radar_choices VALUES(?,1,'relevant',1)", (sid,))
        before = tuple(
            db.conn.execute("SELECT * FROM subscriptions WHERE id=?", (sid,)).fetchone()
        )
        settings, rows, linked = _load(service, sid)
        app = App()

        def dialog():
            return RadarDialog(
                service,
                Mock(),
                lambda: True,
                "",
                rows,
                sid,
                settings,
                linked,
                originals[0],
            )

        async with app.run_test(size=(120, 38)) as pilot:
            await app.push_screen(dialog())
            await pilot.pause()
            await pilot.press("escape")
            assert service.list_sources(dest) == []
            await app.push_screen(dialog())
            await pilot.pause()
            screen = app.screen
            action = screen.query_one("#radar-action", Select)
            action.focus()
            await pilot.press("enter", "down", "enter")
            await pilot.pause()
            screen.query_one("#radar-list", Select).value = dest
            await pilot.pause()
            await press(pilot, app, "#radar-preview")
            text = str(screen.query_one("#radar-results").content)
            assert all(
                word in text
                for word in (
                    "trial",
                    "excluded",
                    "memory",
                    "A12",
                    "publication",
                    "Third",
                    "unchanged",
                )
            )
            screen.query_one("#radar-overlap", Input).value = "5"
            await pilot.pause()
            assert screen.query_one("#radar-save", Button).disabled
            await press(pilot, app, "#radar-preview")
            await press(pilot, app, "#radar-save")
            (copy,) = service.list_sources(dest)
            assert copy != sid
            assert RadarStore(db).get(copy).profile.overlap_days == 5
            assert service.list_watchlists_for_source(sid) == originals
            for table in (
                "radar_progress",
                "radar_analysis_settings",
                "radar_choices",
                "radar_observations",
            ):
                assert not db.conn.execute(
                    f"SELECT 1 FROM {table} WHERE source_id=?", (copy,)
                ).fetchall()
            copied, rows, members = _load(service, copy)
            await app.push_screen(
                RadarDialog(
                    service, Mock(), lambda: True, "", rows, copy, copied, members, dest
                )
            )
            await pilot.pause()
            app.screen.query_one("#radar-query", Input).value = "new query"
            await pilot.pause()
            await press(pilot, app, "#radar-preview")
            await press(pilot, app, "#radar-save")
            assert RadarStore(db).get(copy).profile.query == "new query"
            assert RadarStore(db).get(sid) == settings
            assert (
                tuple(
                    db.conn.execute(
                        "SELECT * FROM subscriptions WHERE id=?", (sid,)
                    ).fetchone()
                )
                == before
            )


async def test_read_history_keyboard_returns_to_discovered_paper(monkeypatch):
    from Tests.Subscriptions import test_radar_collection as shared
    from tldw_chatbook.Subscriptions import radar_collection as radar

    app = _build_test_app()
    app.service_policy_enforcer = Mock()
    wid = _seed_watchlist(app, items=0)
    db = app.subscriptions_db
    sid = radar.save_watch(
        db,
        "Lab",
        radar.RadarProfile(query="memory", providers=("arxiv",), required=("agents",)),
        watchlist_id=wid,
        frequency=3600,
    )

    async def fetch(*_):
        url = "https://arxiv.org/abs/2601.01234v2"
        return shared.ProviderPage(
            "arxiv",
            "all:memory",
            "complete",
            (dict(shared.PAPER, id=url, title="Memory agents", url=url),),
            1,
        )

    monkeypatch.setattr(radar, "fetch_page", fetch)
    service = shared.LocalWatchlistsService(db_factory=lambda: db, radar_policy=Mock())
    run = await shared.check(service, sid)
    async with _open_artifacts(app, wid, size=(120, 38), visual=True) as (
        screen,
        pilot,
        host,
    ):
        screen.active_section = "items"
        async with asyncio.timeout(15):
            while not screen.query("#items-table") or not screen._loaded_items:
                await pilot.pause(0.05)
        item = screen._loaded_items[0]
        screen.query_one("#watchlists-items-pane").select_item_by_id(str(item["id"]))
        screen.query_one("#items-table").focus()
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.press("v")
        await host.workers.wait_for_complete()
        await pilot.pause()
        text = str(host.screen.query_one("#radar-discovery").content)
        assert all(
            word in text
            for word in (
                "agents",
                "abstract",
                "arxiv",
                "v2",
                f"run {run['run_id']}",
                "complete",
            )
        )
        await pilot.press("escape")
        await pilot.pause()
        assert host.screen is screen
        assert screen._selected_content_item["id"] == item["id"]
        assert screen.focused.id == "items-table"


@pytest.mark.parametrize("size", [(80, 24), (120, 38)])
async def test_keyboard_mixed_radar_journey_and_late_navigation(monkeypatch, size):
    from Tests.Subscriptions import test_radar_collection as shared
    from tldw_chatbook.UI.Watchlists_Modules import radar_details

    app = _build_test_app()
    app.service_policy_enforcer = Mock()
    wid = _seed_watchlist(app, items=1)
    db = app.subscriptions_db

    async def fetch(profile, provider, window):
        return shared.ProviderPage(provider, "memory", "complete", (shared.PAPER,), 1)

    monkeypatch.setattr(shared.radar, "fetch_page", fetch)
    async with _open_artifacts(app, wid, size=size, visual=True) as (
        screen,
        pilot,
        host,
    ):

        async def settle():
            await pilot.pause()
            await host.workers.wait_for_complete()
            await pilot.pause()

        async def reach(target, key="tab"):
            seen = []
            for _ in range(75):
                current = host.screen.focused
                if current and current.id == target:
                    await pilot.pause(0.25)
                    assert current.visible and current.region in host.screen.region, (
                        target,
                        current.region,
                    )
                    return
                seen.append(current.id if current else None)
                chain = [w.id for w in host.screen.focus_chain]
                if target in chain and seen[-1] in chain:
                    distance = (chain.index(target) - chain.index(seen[-1])) % len(
                        chain
                    )
                    key = "shift+tab" if distance > len(chain) // 2 else "tab"
                await pilot.press(key)
            pytest.fail(f"Cannot reach {target} via {seen}")

        async def enter(target, key="tab"):
            await reach(target, key)
            await pilot.press("enter")
            await settle()

        await pilot.press("2")
        await settle()
        await enter("sources-new-radar", "shift+tab")
        await reach("radar-query")
        await pilot.press(*"memory")
        await enter("radar-preview", "shift+tab")
        preview = host.screen.query_one("#radar-results")
        assert "Agent memory" in str(preview.content)
        assert preview.region.overlaps(host.screen.query_one("#radar-scroll").region)
        await enter("radar-save")
        assert screen.active_section == "items"
        sid = db.conn.execute("SELECT source_id FROM radar_profiles").fetchone()[0]
        service = shared.LocalWatchlistsService(
            db_factory=lambda: db, radar_policy=Mock()
        )
        await shared.check(service, sid)
        if not screen.query("#items-table"):
            await enter("wl-grip-items")
        assert screen.query("#items-table")
        await pilot.press("/")
        await enter("items-refresh-button", "shift+tab")
        await reach("items-table")
        assert len(screen._loaded_items) == 2
        await pilot.press("home")
        await settle()
        if (screen._selected_content_item or {}).get("title") != "Agent memory":
            await pilot.press("down", "home")
            await settle()
        if screen._selected_content_item["title"] != "Agent memory":
            await pilot.press("down")
            await settle()
        selected = screen._selected_content_item
        assert selected["title"] == "Agent memory"
        await pilot.press("v")
        await settle()
        receipt = host.screen.query_one("#radar-discovery")
        assert all(
            s in str(receipt.content)
            for s in ("complete", "arxiv", "openalex", "abstract")
        )
        assert receipt.region.overlaps(host.screen.query_one("#radar-scroll").region)
        await reach("radar-open-original")
        await pilot.press("escape")
        await settle()
        assert screen.focused.id == "items-table"
        await pilot.press("/")
        await enter("items-refresh-button", "shift+tab")
        assert screen._selected_content_item["id"] == selected["id"]
        await reach("items-table")
        started, release = asyncio.Event(), asyncio.Event()
        original = radar_details.run_db_off_loop

        async def delayed(*args, **kwargs):
            data = await original(*args, **kwargs)
            started.set()
            await release.wait()
            return data

        monkeypatch.setattr(radar_details, "run_db_off_loop", delayed)
        await pilot.press("v")
        await asyncio.wait_for(started.wait(), 10)
        await pilot.press("2")
        release.set()
        await settle()
        assert host.screen is screen and screen.active_section == "sources"
