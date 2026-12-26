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


async def _wait_for_read_start(pilot, screen):
    """Use the local read retry once if the initial lookup hit its deadline."""
    await _wait(
        pilot,
        lambda: screen.query("#wc-setup-briefing, #wc-retry-local-snapshot"),
        "local read",
    )
    if screen.query("#wc-retry-local-snapshot"):
        assert not screen.query("#wc-setup-briefing")
        assert await pilot.click("#wc-retry-local-snapshot")
    await _wait(pilot, lambda: screen.query("#wc-setup-briefing"), "setup invitation")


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
        assert screen.query("#artifacts-edit-schedule")
        if item_count:
            await _wait(
                pilot,
                lambda: screen.focused is screen.query_one("#artifacts-preview-inputs"),
                "preview focus",
            )
            await pilot.press("tab")
            assert screen.focused is screen.query_one("#artifacts-generate-button")
            await pilot.press("tab")
            choice = screen.query_one("#artifacts-edit-schedule", Button)
            assert screen.focused is choice and str(choice.label) == "Choose a schedule"
            await pilot.press("enter")
            await _wait(
                pilot, lambda: host.screen.query("#briefing-schedule-kind"), "review"
            )
            await pilot.press("enter", "down", "down", "enter")
            await _wait(
                pilot,
                lambda: not host.screen.query_one("#briefing-schedule-save").disabled,
                "rolling preview",
            )
            await pilot.press("escape")
            await _wait(pilot, lambda: host.screen is screen, "back to guide")
            assert screen.focused is choice
            assert not db.list_briefing_schedules()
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
            await pilot.press("shift+tab", "enter")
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


@pytest.mark.parametrize("size", [(80, 24), (160, 42)])
async def test_keyboard_first_briefing_from_feed_to_saved_text(monkeypatch, size):
    from datetime import datetime, timezone

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    app = _build_test_app()
    chat = _FakeChat()
    _use_fake_chat(monkeypatch, chat)
    app._cli_no_splash = True
    async with app.run_test(size=size) as pilot:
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

        async def continue_to(target):
            await _wait(
                pilot,
                lambda: any(w.is_mounted for w in screen.query("#" + target)),
                target,
            )
            await pilot.pause()
            tabs = 0
            if getattr(screen.focused, "id", None) != target:
                tabs = 1
                await pilot.press("tab")
            print("handoff", size, target, tabs, flush=True)
            assert screen.focused is screen.query_one("#" + target), (
                target,
                screen.focused,
            )
            assert screen.focused in screen._compositor.visible_widgets
            await pilot.press("enter")

        await continue_to("wc-setup-briefing")
        await _wait(pilot, lambda: app.screen.query("#watchlist-name-input"), "name")
        await pilot.press(*"Daily", "enter")
        await continue_to("artifacts-input-add")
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
        await pilot.resize_terminal(100, 30)
        await pilot.resize_terminal(*size)
        await continue_to("artifacts-input-check")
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
        await continue_to("artifacts-generate-button")
        await _wait(pilot, lambda: screen.query("#briefing-open-latest"), "saved text")
        await continue_to("briefing-open-latest")
        await _wait(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "artifacts-reader",
            "saved reader",
        )
        assert [row["status"] for row in db.list_briefings(wid)] == ["complete"]
        assert not db.list_briefing_schedules()
        assert len(chat.calls) == 1


async def test_add_and_check_updates_a_guide_that_was_still_loading(monkeypatch):
    import asyncio
    import threading
    from datetime import datetime, timezone

    from tldw_chatbook.UI.Watchlists_Modules import briefing_reader

    app = _build_test_app()
    wid = app.watchlist_bundle_service.create("Daily")["id"]
    db = app.watchlist_bundle_service.db
    read_state = briefing_reader.read_watchlist_briefing_state
    hold, reading, release = (threading.Event() for _ in range(3))
    before_refresh = []

    def slow_read(*args, **kwargs):
        state = read_state(*args, **kwargs)
        if hold.is_set():
            hold.clear()
            reading.set()
            release.wait(30)
        return state

    async def check(*, runtime_backend, source_id):
        # Finish only after the guide has read its inputs from before the check.
        while not reading.is_set():
            await asyncio.sleep(0.01)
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
        # The refresh after the check may publish before the test looks again.
        before_refresh.append(screen._briefing_inputs)
        return {"status": "completed", "found_count": 1, "processed_count": 1}

    monkeypatch.setattr(briefing_reader, "read_watchlist_briefing_state", slow_read)
    monkeypatch.setattr(app, "watchlists_operation_coordinator", None, raising=False)
    try:
        async with _open_artifacts(app, wid, visual=True) as (screen, pilot, _host):
            monkeypatch.setattr(screen._controller, "check_now", check)
            said = []
            monkeypatch.setattr(
                screen, "_notify_watchlists", lambda text, **_: said.append(text)
            )
            await _activate(pilot, screen, "#artifacts-start-setup")
            await _wait(pilot, lambda: screen.query("#artifacts-input-add"), "guide")
            await _activate(pilot, screen, "#artifacts-input-add")
            await _wait(
                pilot,
                lambda: getattr(screen.focused, "id", None) == "sources-create-name",
                "new feed",
            )
            await pilot.press(*"News", "tab", *"https://example.org/feed.xml")
            hold.set()
            await _activate(pilot, screen, "#sources-create-check")
            await _wait(
                pilot,
                lambda: reading.is_set() and not screen._checks_in_flight,
                "check finished during the read",
            )
            assert before_refresh == [None]
            release.set()
            await _wait(
                pilot,
                lambda: (
                    screen.query("#artifacts-input-preview")
                    and "Morning news"
                    in str(screen.query_one("#artifacts-input-preview").content)
                ),
                "collected headline",
            )
            assert "The briefing guide updates when the check finishes." in said
            assert not any(text.startswith("Open 3 Runs") for text in said)
    finally:
        release.set()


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
        await _wait_for_read_start(pilot, screen)
        await pilot.pause()

        def paint():
            return "\n".join(
                line.text.rstrip() for line in screen._compositor.render_strips()
            )

        assert "Set up a daily briefing" in paint()
        assert "Choose an article to read" not in paint()
        assert "No matching items" not in paint()
        assert await pilot.click("#wc-setup-briefing")
        await _wait(pilot, lambda: host.screen.query("#watchlist-name-input"), "name")
        await pilot.press(*"Daily", "enter")
        await _wait(pilot, lambda: screen.query("#artifacts-input-add"), "add")
        await pilot.pause()
        frame = paint()
        assert "Add feed" in frame and "Link existing" in frame
        assert "Use live example feeds" not in frame
        assert "New source" not in frame


async def test_done_after_writing_last_story_confirms_the_saved_result(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    app = _build_test_app()
    wid = _seed_watchlist(app, items=1)
    db = app.watchlist_bundle_service.db
    chat = _FakeChat()
    _use_fake_chat(monkeypatch, chat)
    async with _open_artifacts(app, wid, visual=True) as (screen, pilot, host):
        notices = []
        notify = screen._notify_watchlists

        def record_notice(msg, **kwargs):
            notices.append(str(msg))
            return notify(msg, **kwargs)

        monkeypatch.setattr(screen, "_notify_watchlists", record_notice)
        await _activate(pilot, screen, "#artifacts-start-setup")
        await _wait(pilot, lambda: screen.query("#briefing-setup-back"), "guide")
        await _activate(pilot, screen, "#artifacts-generate-button")
        await _wait(pilot, lambda: screen.query("#briefing-open-latest"), "written")
        heading = str(screen.query_one("#briefing-setup-step", Static).content)
        assert "Saved Morning AI Brief" in heading and "1 story covered" in heading
        assert "0 remaining" in str(
            screen.query_one("#artifacts-input-status", Static).content
        )
        assert screen.query("#artifacts-edit-schedule")
        assert not screen.query("#briefing-setup-quiet")
        await _activate(pilot, screen, "#briefing-setup-done")
        await _wait(pilot, lambda: not screen.query("#briefing-setup-back"), "done")
        assert "Saved Morning AI Brief" in notices[-1]
        assert [row["status"] for row in db.list_briefings(wid)] == ["complete"]
        assert len(chat.calls) == 1 and not db.list_briefing_schedules()


async def test_saved_schedule_and_quiet_inputs_do_not_offer_another_setup():
    app = _build_test_app()
    wid = _seed_watchlist(app, items=0)
    app.subscriptions_db.set_watchlist_briefing_settings(
        wid, briefing_cadence_seconds=86400
    )
    async with _open_artifacts(app, wid, visual=True) as (screen, pilot, host):
        assert screen.query("#artifacts-input-off")
        assert not screen.query("#artifacts-start-setup")
        assert (
            "schedule anyway"
            not in str(
                screen.query_one("#artifacts-input-status", Static).content
            ).lower()
        )


async def test_aggregate_briefings_require_explicit_choice_and_revalidate_identity():
    app = _build_test_app()
    service = app.watchlist_bundle_service
    db = service.db
    wid = _seed_watchlist(app)
    db.update_briefing(
        db.insert_briefing(wid), status="complete", body_markdown="Saved here"
    )
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=86400)
    other = service.create("[bold]Other")["id"]
    async with _open_artifacts(app, None, visual=True) as (screen, pilot, host):
        assert "Choose a Watchlist" in str(
            screen.query_one("#artifacts-scope-note", Static).content
        )
        assert "No saved" not in str(
            screen.query_one("#artifacts-detail", Static).content
        )
        assert "[bold]Other" in str(
            screen.query_one(f"#briefing-choice-{other}", Button).label
        )
        assert "Off" in str(
            screen.query_one(f"#briefing-timing-{other}", Static).content
        )
        timing = str(screen.query_one(f"#briefing-timing-{wid}", Static).content)
        assert (
            "Last text written" in timing
            and "Next attempt" in timing
            and "Never" not in timing
        )
        start = screen.query_one("#artifacts-start-setup", Button)
        start.focus()
        await pilot.press("enter")
        await _wait(pilot, lambda: host.screen is not screen, "choice")
        await pilot.press("escape")
        await _wait(
            pilot, lambda: host.screen is screen and screen.focused is start, "cancel"
        )
        service.delete(other)
        screen.query_one(f"#briefing-choice-{other}", Button).press()
        await _wait(
            pilot,
            # Removing the old page precedes mounting its replacement.
            lambda: (
                not screen.query(f"#briefing-choice-{other}")
                and screen.query(f"#briefing-choice-{wid}")
            ),
            "refreshed Watchlists after a stale choice",
        )
        assert screen._briefing_watchlist_id() is None
        before = db.conn.total_changes
        screen.query_one(f"#briefing-choice-{wid}", Button).press()
        await _wait(pilot, lambda: bool(screen._selected_briefing), "saved briefing")
        assert screen._briefing_watchlist_id() == wid
        assert screen._selected_briefing["body_markdown"] == "Saved here"
        assert db.conn.total_changes == before


async def test_aggregate_read_failure_is_retryable_and_distinct_from_zero_lists(
    monkeypatch,
):
    app = _build_test_app()
    db = app.watchlist_bundle_service.db
    with monkeypatch.context() as patch:

        def broken(*args, **kwargs):
            raise RuntimeError("private error")

        patch.setattr(db, "list_briefing_choices", broken, raising=False)
        async with _open_artifacts(app, None, visual=True) as (screen, pilot, host):
            assert "Could not" in str(
                screen.query_one("#briefing-choices-status", Static).content
            )
            patch.undo()
            screen.query_one("#briefing-choices-retry", Button).press()
            await _wait(
                pilot,
                lambda: (
                    "Create"
                    in str(screen.query_one("#briefing-choices-status", Static).content)
                ),
                "empty choices",
            )
            assert not screen.query_one("#artifacts-input-new", Button).disabled


async def test_short_editor_global_help_and_pane_cycle_keep_draft():
    app = _build_test_app()
    app._cli_no_splash = True
    async with app.run_test(size=(80, 24)) as pilot:
        await _wait(pilot, lambda: app._ui_ready, "startup")
        await pilot.press("ctrl+5")
        await _wait(pilot, lambda: app.screen.query("#wc-setup-briefing"), "empty read")
        screen = app.screen
        preferred = screen.region_layout
        await pilot.press("n")
        await _wait(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "sources-create-name",
            "name",
        )
        await pilot.press(*"Daily", "tab")
        field = screen.focused
        assert field.id == "sources-create-url"
        await pilot.press("f6")
        assert screen.focused is not field
        assert screen.focused in screen._compositor.visible_widgets
        await pilot.press("f6", "f6")
        assert screen.focused.id == "wl-region-items"
        await pilot.press("f1")
        await _wait(pilot, lambda: app.screen is not screen, "help")
        await pilot.press("escape")
        await _wait(pilot, lambda: app.screen is screen, "return")
        assert screen.query_one("#sources-create-name").value == "Daily"
        assert screen.region_layout == preferred
        assert not app.watchlist_bundle_service.list_watchlists()


async def test_guide_follows_independent_receipt_without_claiming_it(monkeypatch):
    import asyncio

    from tldw_chatbook.Subscriptions.briefing_service import accept_briefing
    from tldw_chatbook.Subscriptions.watchlists_operation_coordinator import (
        WatchlistsOperationCoordinator,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    app = _build_test_app()
    wid = _seed_watchlist(app, items=1)
    db = app.watchlist_bundle_service.db
    coordinator = WatchlistsOperationCoordinator(
        local_service=app.local_watchlists_service, briefing_db=db
    )
    async with _open_artifacts(app, wid, visual=True) as (screen, pilot, host):
        await _activate(pilot, screen, "#artifacts-start-setup")
        await _wait(pilot, lambda: screen.query("#briefing-setup-back"), "guide")
        winner = await accept_briefing(db, wid)
        rid = winner["id"]
        following = asyncio.create_task(
            screen._follow_coordinated_briefing(db, wid, None, coordinator)
        )
        await _wait(
            pilot,
            lambda: screen._durable_briefing_reload_target == (wid, rid),
            "existing receipt",
        )
        db.update_briefing(rid, status="complete", body_markdown="Independent")
        await following
        await _wait(
            pilot,
            lambda: (
                screen._loaded_briefings
                and screen._loaded_briefings[0]["status"] == "complete"
            ),
            "saved row",
        )
        assert not coordinator.active_receipt_ids
        assert not screen._briefing_setup.confirmation(screen)
        assert screen._briefing_setup.attempt_id is None
