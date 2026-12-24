"""TASK-47560.6/.7 • first feed through the production Watchlists screen."""

import asyncio

import pytest
from textual.widgets import Button, Input, Select

from Tests.UI.app_factory import _build_test_app
from Tests.UI.full_app_destination_context import full_app_destination_context
from tldw_chatbook.UI.Watchlists_Modules.watchlists_workbench import WatchlistsWorkbench

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def _until(pilot, predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await pilot.pause(0.05)


@pytest.mark.parametrize("shortcut", [False, True])
async def test_delayed_source_mount_opens_once_and_cancel_restores_caller(shortcut):
    app = _build_test_app()
    host = full_app_destination_context(app, "watchlists_collections")
    async with host.run_test(size=(100, 30)) as pilot:
        screen = host.context_screen
        await _until(pilot, lambda: screen.query("#wc-empty-create-source"))
        caller = screen.query_one("#wc-empty-create-source")
        caller.focus()
        await pilot.pause()
        assert screen.focused is caller
        workbench = screen.query_one(WatchlistsWorkbench)
        apply = workbench.apply_section_view
        delayed = False

        async def delayed_apply(**kwargs):
            nonlocal delayed
            if not delayed:
                delayed = True
                await asyncio.sleep(0.2)
            return await apply(**kwargs)

        workbench.apply_section_view = delayed_apply
        if shortcut:
            await pilot.press("n")
        else:
            assert await pilot.click(caller)
        await _until(pilot, lambda: screen.query("#sources-table"))
        await _until(
            pilot, lambda: getattr(app.focused, "id", None) == "sources-create-name"
        )
        assert delayed
        assert app.focused.id == "sources-create-name"
        await pilot.press("x")
        assert app.focused.value == "x"
        if shortcut:
            await pilot.press("escape")
        else:
            assert await pilot.click("#sources-create-cancel")
        await _until(pilot, lambda: screen.active_section == "items")
        await _until(pilot, lambda: getattr(app.focused, "id", None) == caller.id)
        assert not screen.query("#sources-create-form")


@pytest.mark.parametrize("existing", [False, True])
async def test_inline_destination_retains_draft_and_files_one_source(existing):
    app = _build_test_app()
    service = app.local_watchlists_service
    bundle = app.watchlist_bundle_service
    url = "https://news.example.org/rss"
    if existing:
        await service.create_source({"name": "News", "url": url, "source_type": "rss"})
    host = full_app_destination_context(app, "watchlists_collections")
    async with host.run_test(size=(160, 42)) as pilot:
        screen = host.context_screen
        screen.active_section = "sources"
        await _until(pilot, lambda: screen.query("#sources-new-button"))
        await pilot.pause()
        assert await pilot.click("#sources-new-button")
        await _until(
            pilot, lambda: getattr(app.focused, "id", None) == "sources-create-name"
        )
        await pilot.press(*"News", "tab", *url)
        assert await pilot.click("#sources-create-new-watchlist")
        await _until(
            pilot, lambda: getattr(app.focused, "id", None) == "watchlist-name-input"
        )
        await pilot.press("escape")
        await _until(pilot, lambda: app.screen is screen)
        assert not bundle.list_watchlists()
        assert screen.query_one("#sources-create-url", Input).value == url
        assert await pilot.click("#sources-create-new-watchlist")
        await _until(
            pilot, lambda: getattr(app.focused, "id", None) == "watchlist-name-input"
        )
        await pilot.press(*"Daily", "enter")
        await _until(pilot, lambda: app.screen is screen)
        await _until(pilot, lambda: bundle.get_watchlist_by_name_ci("Daily"))
        watchlist_id = bundle.get_watchlist_by_name_ci("Daily")["id"]
        await _until(
            pilot,
            lambda: (
                screen.query_one("#sources-create-watchlist", Select).value
                == watchlist_id
            ),
        )
        assert screen.query_one("#sources-create-name", Input).value == "News"
        assert screen.query_one("#sources-create-url", Input).value == url
        assert bundle.list_sources(watchlist_id) == []
        assert await pilot.click("#sources-create-submit")
        await _until(pilot, lambda: bundle.list_sources(watchlist_id))
        assert bundle.list_sources(watchlist_id) == [
            await service.find_source_id_by_url(url)
        ]
        assert len(await service.list_sources()) == 1


@pytest.mark.parametrize(
    "size, cadence", [((100, 30), None), ((160, 42), 3600), ((235, 52), 43200)]
)
async def test_filled_labels_and_invalid_address_recovery_leave_schedule_unchanged(
    size, cadence
):
    app = _build_test_app()
    bundle = app.watchlist_bundle_service
    watchlist_id = bundle.create("Daily")["id"]
    db = bundle.db
    if cadence is not None:
        other = db.add_subscription(
            name="Already checked", type="rss", source="https://other.example.org/rss"
        )
        bundle.add_source(watchlist_id, other)
    original = set(bundle.list_sources(watchlist_id))
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=cadence)

    def schedule():
        with db.transaction() as conn:
            return dict(
                conn.execute(
                    "SELECT * FROM watchlists WHERE id = ?", (watchlist_id,)
                ).fetchone()
            )

    before = schedule()
    host = full_app_destination_context(app, "watchlists_collections")
    async with host.run_test(size=size) as pilot:
        screen = host.context_screen
        await _until(pilot, lambda: screen._tree_watchlists)
        screen.action_new_source()
        await _until(
            pilot, lambda: getattr(app.focused, "id", None) == "sources-create-name"
        )
        screen.query_one("#sources-create-name", Input).value = "Morning"
        url = screen.query_one("#sources-create-url", Input)
        url.value = "invalid"
        tags = screen.query_one("#sources-create-tags", Input)
        tags.value = "news"
        destination = screen.query_one("#sources-create-watchlist", Select)
        destination.value = watchlist_id
        frequency = screen.query_one("#sources-create-frequency", Select)
        frequency.value = 86400
        await pilot.pause()
        form = screen.query_one("#sources-create-form")
        strips = screen._compositor.render_strips()
        painted = "\n".join(
            strip.text for strip in strips[form.region.y : form.region.bottom]
        )
        for label in (
            "Name",
            "URL",
            "Type",
            "Watchlist",
            "Tags",
            "Feed checks",
            "briefing",
            "RSS",
            "Atom",
            "Web page",
        ):
            assert label in painted, painted
        assert await pilot.click("#sources-create-submit")
        assert app.focused is url
        error = form.query_one("#sources-create-url-error")
        assert error.display and "https://" in str(error.render())
        assert (
            tags.value == "news"
            and destination.value == watchlist_id
            and frequency.value == 86400
        )
        assert set(bundle.list_sources(watchlist_id)) == original
        url.value = "https://example.org/feed"
        await pilot.pause()
        assert not error.display
        assert await pilot.click("#sources-create-submit")
        await _until(pilot, lambda: set(bundle.list_sources(watchlist_id)) - original)
        (source_id,) = set(bundle.list_sources(watchlist_id)) - original
        assert db.get_subscription(source_id)["check_frequency"] == 86400
        assert schedule() == before


async def test_inline_name_conflict_and_backend_roundtrip_keep_the_original_choice():
    app = _build_test_app()
    bundle = app.watchlist_bundle_service
    original = bundle.create("Morning")["id"]
    host = full_app_destination_context(app, "watchlists_collections")
    async with host.run_test(size=(160, 42)) as pilot:
        screen = host.context_screen
        await _until(pilot, lambda: screen._tree_watchlists)
        screen.action_new_source()
        await _until(
            pilot, lambda: getattr(app.focused, "id", None) == "sources-create-name"
        )
        destination = screen.query_one("#sources-create-watchlist", Select)
        destination.value = original
        url = screen.query_one("#sources-create-url", Input)
        url.value = "https://example.org/feed"
        screen.query_one("#sources-create-name", Input).value = "Finance"
        screen.query_one("#sources-create-tags", Input).value = "daily, finance"
        screen.query_one("#sources-create-type", Select).value = "atom"
        screen.query_one("#sources-create-frequency", Select).value = 86400
        await pilot.pause()
        assert destination.value == screen._source_create_draft_destination == original
        assert await pilot.click("#sources-create-new-watchlist")
        await _until(pilot, lambda: app.screen is not screen)
        # Another writer claims the name after the dialog's duplicate check
        # snapshot. The write must neither suffix it nor pick their list.
        conflict = bundle.create("Daily")["id"]
        await pilot.press(*"Daily", "enter")
        await _until(
            pilot, lambda: app.screen is screen and not screen._tree_write_active
        )
        assert destination.value == original
        assert len(bundle.list_watchlists()) == 2

        assert await pilot.click("#sources-create-new-watchlist")
        await _until(pilot, lambda: app.screen is not screen)
        screen.runtime_backend = "server"
        screen.runtime_backend = "local"
        await pilot.press(*"Evening", "enter")
        await _until(
            pilot, lambda: app.screen is screen and not screen._tree_write_active
        )
        assert bundle.get_watchlist_by_name_ci("Evening") is None
        assert not bundle.list_sources(conflict)
        assert destination.value == original
        assert url.value == "https://example.org/feed"
        assert screen.query_one("#sources-create-tags", Input).value == "daily, finance"
        assert screen.query_one("#sources-create-type", Select).value == "atom"
        assert screen.query_one("#sources-create-frequency", Select).value == 86400
        assert await pilot.click("#sources-create-submit")
        await _until(pilot, lambda: bundle.list_sources(original))
        assert len(bundle.list_sources(original)) == 1
        assert len(bundle.list_watchlists()) == 2
        assert not bundle.list_sources(conflict)


@pytest.mark.parametrize("denied", [False, True])
async def test_initial_read_timeout_can_recover_setup_without_mutation(
    monkeypatch, denied
):
    from Tests.UI.test_destination_shells import PolicyDeniedWatchlistsScopeService

    app = _build_test_app()
    db = app.subscriptions_db
    if denied:
        app.watchlist_scope_service = PolicyDeniedWatchlistsScopeService()
    else:
        original = app.watchlist_scope_service.list_watch_items
        calls = []

        async def delayed_read(**kwargs):
            calls.append(kwargs["runtime_backend"])
            if len(calls) == 1:
                raise TimeoutError
            return await original(**kwargs)

        monkeypatch.setattr(
            app.watchlist_scope_service, "list_watch_items", delayed_read
        )
    host = full_app_destination_context(app, "watchlists_collections")
    async with host.run_test(size=(100, 30)) as pilot:
        screen = host.context_screen
        await _until(pilot, lambda: screen.query("#wc-service-error"))
        await pilot.pause()
        assert not screen.query("#wc-setup-briefing")
        if denied:
            assert not screen.query("#wc-retry-local-snapshot")
            return
        reads_before_retry = len(calls)
        before = db.conn.total_changes
        action = screen.query_one("#wc-retry-local-snapshot")
        assert (
            "Retry loading" in screen._compositor.render_strips()[action.region.y].text
        )
        assert action.has_focus
        await pilot.press("enter")
        await _until(pilot, lambda: screen.query("#wc-setup-briefing"))
        await pilot.pause()
        assert screen.query_one("#wc-setup-briefing").has_focus
        assert len(calls) > reads_before_retry and set(calls) == {"local"}
        assert not screen.query("#wc-service-error")
        assert db.conn.total_changes == before


async def test_delayed_naming_request_cannot_retarget_the_next_form(monkeypatch):
    from tldw_chatbook.UI.Watchlists_Modules.sources_pane import SourcesPane

    app = _build_test_app()
    bundle = app.watchlist_bundle_service
    original = bundle.create("Original")["id"]
    host = full_app_destination_context(app, "watchlists_collections")
    async with host.run_test(size=(160, 42)) as pilot:
        screen = host.context_screen
        await _until(pilot, lambda: screen._tree_watchlists)
        screen.action_new_source()
        await _until(
            pilot, lambda: getattr(app.focused, "id", None) == "sources-create-name"
        )
        pane = screen.query_one(SourcesPane)
        destination = pane.query_one("#sources-create-watchlist", Select)
        destination.value = original
        await pilot.pause()
        flows = []
        monkeypatch.setattr(screen, "_start_tree_write", flows.append)

        async def stale_name(**kwargs):
            return "Late choice"

        monkeypatch.setattr(screen, "_prompt_watchlist_name", stale_name)
        pane.query_one("#sources-create-new-watchlist", Button).press()
        await _until(pilot, lambda: flows)
        screen.runtime_backend = "server"
        screen.runtime_backend = "local"
        await flows[0]()
        await pilot.pause()
        assert bundle.get_watchlist_by_name_ci("Late choice") is None
        assert destination.value == original


async def test_destination_committed_before_cancel_does_not_retarget_reopened_form(
    monkeypatch,
):
    from tldw_chatbook.UI.Watchlists_Modules import source_creation

    app = _build_test_app()
    service = app.watchlist_bundle_service
    original = service.create("Original")["id"]
    host = full_app_destination_context(app, "watchlists_collections")
    inserted, resume = asyncio.Event(), asyncio.Event()
    real_read = source_creation.run_db_off_loop

    async def hold_result(db, operation, *args, **kwargs):
        result = await real_read(db, operation, *args, **kwargs)
        if operation == service.create_with_sources:
            inserted.set()
            await resume.wait()
        return result

    async def name(**kwargs):
        return "Already saved"

    async with host.run_test(size=(160, 42)) as pilot:
        screen = host.context_screen
        await _until(pilot, lambda: screen._tree_watchlists)
        monkeypatch.setattr(source_creation, "run_db_off_loop", hold_result)
        monkeypatch.setattr(screen, "_prompt_watchlist_name", name)
        screen.action_new_source()
        await _until(
            pilot, lambda: getattr(app.focused, "id", None) == "sources-create-name"
        )
        screen.query_one("#sources-create-new-watchlist", Button).press()
        await _until(pilot, inserted.is_set)
        try:
            screen.query_one("#sources-create-cancel", Button).press()
            await _until(pilot, lambda: screen.active_section == "items")
            screen.action_new_source()
            await _until(
                pilot, lambda: getattr(app.focused, "id", None) == "sources-create-name"
            )
            screen.query_one("#sources-create-watchlist", Select).value = original
            screen.query_one(
                "#sources-create-url", Input
            ).value = "https://example.org/new"
            await pilot.pause()
        finally:
            resume.set()
        await _until(pilot, lambda: not screen._tree_write_active)
        saved = service.get_watchlist_by_name_ci("Already saved")
        assert saved and not service.list_sources(saved["id"])
        assert screen.query_one("#sources-create-watchlist", Select).value == original
        assert (
            screen.query_one("#sources-create-url", Input).value
            == "https://example.org/new"
        )
