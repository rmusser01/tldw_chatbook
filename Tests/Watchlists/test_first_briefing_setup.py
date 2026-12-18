"""First local briefing, from the real Read entry to a saved result."""

import pytest
from textual.widgets import Button, Static

from Tests.UI.app_factory import _build_test_app
from Tests.Watchlists.test_watchlists_artifacts_pane import (
    _FakeChat,
    _open_artifacts,
    _seed_watchlist,
    _use_fake_chat,
)
from tldw_chatbook.UI.Screens.watchlists_collections_screen import (
    WatchlistsCollectionsScreen,
)


pytestmark = [pytest.mark.ui, pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def _wait(pilot, predicate, description):
    for _ in range(120):
        await pilot.pause(0.05)
        if predicate():
            return
    raise AssertionError(f"Timed out waiting for {description}")


async def _activate(pilot, screen, selector):
    """Reach a mounted action with the keyboard, including after recomposition."""
    await _wait(pilot, lambda: bool(screen.query(selector)), selector)
    for _ in range(65):
        if screen.focused is screen.query_one(selector):
            await pilot.press("enter")
            return
        await pilot.press("tab")
    raise AssertionError(f"{selector} unreachable from the keyboard")


async def test_empty_read_create_and_cancel_preserves_named_list():
    app = _build_test_app()
    app._cli_no_splash = True
    async with app.run_test(size=(160, 42)) as pilot:
        await _wait(pilot, lambda: app._ui_ready, "shell startup")
        await pilot.press("ctrl+5")
        await _wait(
            pilot, lambda: bool(app.screen.query("#wc-empty-create-source")), "Read"
        )
        screen = app.screen
        assert isinstance(screen, WatchlistsCollectionsScreen)
        assert screen.active_section == "items"
        start = screen.query_one("#wc-setup-briefing", Button)
        assert "Set up a daily briefing" in str(start.label)
        assert screen.region.contains_region(start.region)
        await _activate(pilot, screen, "#wc-setup-briefing")
        await _wait(pilot, lambda: app.screen is not screen, "name dialog")
        await pilot.press("escape")
        assert not app.watchlist_bundle_service.list_watchlists()
        await _activate(pilot, screen, "#wc-setup-briefing")
        await _wait(
            pilot, lambda: app.screen.query("#watchlist-name-input"), "name input"
        )
        await pilot.press(*"Daily", "enter")
        await _wait(pilot, lambda: screen.query("#artifacts-input-add"), "add feed")
        wid = app.watchlist_bundle_service.list_watchlists()[0]["id"]
        assert screen.tree_scope.watchlist_id == wid
        assert not screen.query("#artifacts-edit-schedule")
        await pilot.press("escape")
        await _wait(pilot, lambda: screen.active_section == "items", "back to Read")
        assert app.watchlist_bundle_service.list_watchlists()[0]["name"] == "Daily"
        assert app.subscriptions_db.list_briefings(wid) == []
        assert app.subscriptions_db.list_briefing_schedules() == []


@pytest.mark.parametrize("item_count", [0, 2])
async def test_guided_review_does_not_activate_recurrence(monkeypatch, item_count):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    app = _build_test_app()
    wid = _seed_watchlist(app, items=item_count)
    db = app.watchlist_bundle_service.db
    chat = _FakeChat()
    _use_fake_chat(monkeypatch, chat)
    async with _open_artifacts(app, wid, visual=True) as (screen, pilot, host):
        assert str(screen.query_one("#wl-tab-artifacts", Button).label) == "Briefings"
        await _activate(pilot, screen, "#artifacts-start-setup")
        await _wait(pilot, lambda: bool(screen.query("#briefing-setup-back")), "guide")
        assert bool(screen.query("#artifacts-edit-schedule")) == (not item_count)
        assert not chat.calls and not db.list_briefings(wid)
        if not item_count:
            await _activate(pilot, screen, "#briefing-setup-quiet")
            await _wait(
                pilot, lambda: not screen.query("#briefing-setup-back"), "finish"
            )
            assert not chat.calls and not db.list_briefings(wid)
        else:
            preview = screen.query_one("#artifacts-input-preview", Static)
            assert preview.display and "Story 1" in str(preview.content)
            assert "quota" in str(
                screen.query_one("#artifacts-scope-note", Static).content
            )
            await _activate(pilot, screen, "#artifacts-generate-button")
            await _wait(
                pilot, lambda: screen.query("#briefing-open-latest"), "written text"
            )
            assert screen.query("#artifacts-edit-schedule")
            await _activate(pilot, screen, "#briefing-open-latest")
            await _wait(
                pilot, lambda: not screen.query("#briefing-setup-back"), "reader"
            )
            assert len(chat.calls) == 1
            rows = db.list_briefings(wid)
            assert [row["status"] for row in rows] == ["complete"]
            assert screen._selected_briefing["id"] == rows[0]["id"]
        assert not db.list_briefing_schedules()


async def test_keyboard_first_briefing_from_feed_to_saved_text(monkeypatch):
    from datetime import datetime, timezone

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    app = _build_test_app()
    chat = _FakeChat()
    _use_fake_chat(monkeypatch, chat)
    app._cli_no_splash = True
    async with app.run_test(size=(160, 42)) as pilot:
        await _wait(pilot, lambda: app._ui_ready, "shell startup")
        await pilot.press("ctrl+5")
        await _wait(pilot, lambda: app.screen.query("#wc-setup-briefing"), "Read")
        screen = app.screen
        service = app.watchlist_bundle_service
        db = service.db
        checks = []

        async def check(*, runtime_backend, source_id):
            checks.append((runtime_backend, source_id))
            db.record_check_result(source_id)
            with db.transaction() as conn:
                conn.execute(
                    "INSERT INTO subscription_items(subscription_id, title, url, created_at) VALUES (?, ?, ?, ?)",
                    (
                        source_id,
                        "Morning news",
                        "https://example.org/a",
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
            return {"status": "completed", "found_count": 1, "processed_count": 1}

        monkeypatch.setattr(app, "watchlists_operation_coordinator", None)
        monkeypatch.setattr(screen._controller, "check_now", check)
        await _activate(pilot, screen, "#wc-setup-briefing")
        await _wait(pilot, lambda: app.screen.query("#watchlist-name-input"), "name")
        await pilot.press(*"Daily", "enter")
        await _activate(pilot, screen, "#artifacts-input-add")
        await _wait(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "sources-create-name",
            "new feed",
        )
        wid = service.list_watchlists()[0]["id"]
        assert screen.query_one("#sources-create-watchlist").value == wid
        await pilot.press(*"News", "tab", *"https://example.org/feed.xml")
        await _activate(pilot, screen, "#sources-create-submit")
        await _wait(
            pilot, lambda: screen.query("#artifacts-input-check"), "return to Check now"
        )
        assert screen.query("#briefing-setup-back")
        assert len(service.list_sources(wid)) == 1
        assert not checks and not chat.calls
        await _activate(pilot, screen, "#artifacts-input-check")
        await _wait(
            pilot,
            lambda: (
                screen.query("#artifacts-input-preview")
                and "Morning news"
                in str(screen.query_one("#artifacts-input-preview").content)
            ),
            "review collected headline",
        )
        assert not chat.calls
        assert checks == [("local", service.list_sources(wid)[0])]
        await _activate(pilot, screen, "#artifacts-generate-button")
        await _wait(pilot, lambda: screen.query("#briefing-open-latest"), "saved text")
        assert [row["status"] for row in db.list_briefings(wid)] == ["complete"]
        assert not db.list_briefing_schedules()
        assert len(chat.calls) == 1


async def test_pick_existing_link_feed_and_restore_guided_settings(monkeypatch):
    from Tests.UI.test_destination_shells import DestinationHarness
    from tldw_chatbook.UI.Watchlists_Modules.watchlist_tree import TreeScope

    app = _build_test_app()
    bundle = app.watchlist_bundle_service
    other = bundle.create("Elsewhere")["id"]
    wid = bundle.create("Daily")["id"]
    db = bundle.db
    sid = db.add_subscription(
        name="News", type="rss", source="https://example.org/news"
    )
    preset = db.insert_briefing_preset(
        "News", roster_json="[]", provider="anthropic", model="reader"
    )
    db.set_watchlist_briefing_settings(wid, default_preset_id=preset)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    async with _open_artifacts(app, None, size=(100, 30), visual=True) as (
        screen,
        pilot,
        host,
    ):
        await pilot.click("#artifacts-start-setup")
        await _wait(
            pilot,
            lambda: host.screen.query(f"#briefing-list-{wid}"),
            "existing choices",
        )
        await pilot.pause()
        assert await pilot.click(f"#briefing-list-{wid}", offset=(3, 0))
        await _wait(pilot, lambda: screen.query("#artifacts-input-link"), "link")
        await _activate(pilot, screen, "#artifacts-input-link")
        await _wait(
            pilot,
            lambda: host.screen.query(f"#wl-add-source-option-{sid}"),
            "source picker",
        )
        await pilot.pause()
        assert await pilot.click(f"#wl-add-source-option-{sid}", offset=(3, 0))
        await _wait(pilot, lambda: screen.query("#artifacts-input-check"), "saved feed")
        assert bundle.list_sources(wid) == [sid]
        assert not bundle.list_sources(other)
        await _activate(pilot, screen, "#artifacts-provider-settings")
        snapshot = screen.save_state()
        assert (
            snapshot["briefing_setup_watchlist"] == wid and snapshot["guided_briefing"]
        )
    host = DestinationHarness(app, "watchlists_collections", restored_state=snapshot)
    async with host.run_test(size=(160, 42)) as pilot:
        screen = host.screen
        await _wait(
            pilot, lambda: screen.query("#briefing-setup-back"), "returned guide"
        )
        assert screen.tree_scope == TreeScope(kind="watchlist", watchlist_id=wid)
        assert not screen.query("#artifacts-edit-schedule")
        screen.tree_scope = TreeScope(kind="watchlist", watchlist_id=other)
        await _wait(
            pilot,
            lambda: not screen.query("#briefing-setup-back"),
            "exit on scope switch",
        )
        assert not db.list_briefings(wid) and not db.list_briefing_schedules()


async def test_old_inactive_member_requires_review_before_quiet(monkeypatch):
    app = _build_test_app()
    wid = _seed_watchlist(app, items=0)
    db = app.subscriptions_db
    sid = app.watchlist_bundle_service.list_sources(wid)[0]
    with db.transaction() as conn:
        conn.execute(
            "UPDATE subscriptions SET last_checked=?, last_successful_check=?, is_active=0 WHERE id=?",
            ("2020-01-01", "2020-01-01", sid),
        )
    async with _open_artifacts(app, wid, visual=True) as (screen, pilot, host):
        await pilot.click("#artifacts-start-setup")
        await _wait(pilot, lambda: screen.query("#briefing-setup-back"), "setup")
        assert not screen.query("#briefing-setup-quiet")
        assert screen.query("#artifacts-input-check")
        status = str(screen.query_one("#artifacts-input-status", Static).content)
        assert "paused" in status and "AI News" in status
        assert not db.list_briefings(wid)


async def test_queue_only_review_offers_mode_without_recurrence():
    app = _build_test_app()
    wid = _seed_watchlist(app)
    app.subscriptions_db.set_watchlist_briefing_settings(wid, selection_mode="curated")
    async with _open_artifacts(app, wid, visual=True) as (screen, pilot, host):
        await pilot.click("#artifacts-start-setup")
        await _wait(pilot, lambda: screen.query("#briefing-setup-back"), "setup")
        assert screen.query("#artifacts-mode-select")
        assert not screen.query("#artifacts-edit-schedule")
        await pilot.click("#artifacts-input-read")
        await _wait(pilot, lambda: screen.active_section == "items", "Read")
        await pilot.press("6")
        await _wait(pilot, lambda: screen.query("#briefing-setup-back"), "resume")
        assert not app.subscriptions_db.list_briefing_schedules()


async def test_no_clipped_first_actions_or_fictitious_reader_at_compact_size():
    from Tests.UI.test_destination_visual_parity_correction import (
        _visual_destination_harness,
    )

    app = _build_test_app()
    host = _visual_destination_harness(app, "watchlists_collections")
    async with host.run_test(size=(100, 30)) as pilot:
        screen = host.screen
        await _wait(pilot, lambda: screen.query("#wc-setup-briefing"), "start")
        await pilot.pause()

        def paint():
            return "\n".join(
                line.text.rstrip() for line in screen._compositor.render_strips()
            )

        assert "Set up a daily briefing" in paint()
        assert "Select a feed to display it here" not in paint()
        assert "No matching items" not in paint()
        assert await pilot.click("#wc-setup-briefing")
        await _wait(pilot, lambda: host.screen.query("#watchlist-name-input"), "name")
        await pilot.press(*"Daily", "enter")
        await _wait(pilot, lambda: screen.query("#artifacts-input-add"), "add")
        await pilot.pause()
        frame = paint()
        assert "Add feed" in frame and "Link existing" in frame
        assert "Use example feeds" not in frame
        assert "New source" not in frame
