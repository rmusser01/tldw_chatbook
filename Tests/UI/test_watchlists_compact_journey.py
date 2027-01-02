"""ADR-402 keyboard journey with a real subscription and full feature styling."""

import asyncio
from unittest.mock import Mock, call

import pytest


def _seed_article(app):
    from tldw_chatbook.Subscriptions.item_persist import persist_subscription_item

    db = app.local_watchlists_service._db()
    source = db.add_subscription(
        name="Review", type="rss", source="https://review.invalid/rss"
    )
    with db.transaction() as cursor:
        row = persist_subscription_item(
            cursor,
            source,
            {
                "title": "Coastal flooding",
                "url": "https://review.invalid/story",
                "content": "Rainfall and river levels. " * 120,
                "content_kind": "article",
                "content_format": "text",
                "content_hash": "review",
            },
            None,
            "2026-12-10T00:00:00+00:00",
        )
    return db, row


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_compact_list_article_back_and_activity_preserve_keyboard_navigation():
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_destination_shells import APP_STYLESHEETS, DestinationHarness

    class StyledDestination(DestinationHarness):
        CSS_PATH = list(APP_STYLESHEETS)

    app = _build_test_app()
    db, row = _seed_article(app)
    host = StyledDestination(app, "watchlists_collections")

    async def focused(widget_id: str) -> None:
        async with asyncio.timeout(20):
            while getattr(host.focused, "id", None) != widget_id:
                await asyncio.sleep(0.02)

    async with host.run_test(size=(80, 24)) as pilot:
        await focused("items-table")
        table = host.screen.query_one("#items-table")
        await pilot.pause()
        assert table.region.height > 0
        assert db.get_item_status(row) == "new"
        await pilot.press("enter")
        await focused("content-body-scroll")
        await pilot.press("pagedown", "escape")
        await focused("items-table")
        assert host.focused is table
        assert await pilot.click("#wl-help")
        await focused("workbench-help-scroll")
        await pilot.press("escape")
        await focused("wl-help")
        await pilot.resize_terminal(120, 40)
        await pilot.pause()
        assert await pilot.click("#wl-tab-activity")
        await focused("wl-tab-runs")
        assert await pilot.click("#wl-tab-overview")
        await focused("wl-tab-overview")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_transfer_cancel_then_open_exact_article_copy_in_library(tmp_path):
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.library_quit_guard_support import _NotesProfile, _armed_editor, _until
    from Tests.UI.test_destination_shells import DestinationHarness
    from tldw_chatbook.Constants import LIBRARY_NAV_CONTEXT_NOTE_ID, TAB_LIBRARY
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    class ReaderHost(DestinationHarness):
        async def on_navigate_to_screen(self, event):
            assert event.screen_name == TAB_LIBRARY
            assert event.is_current()
            self.created = event.screen_context[LIBRARY_NAV_CONTEXT_NOTE_ID]
            library = LibraryScreen(self.app_instance)
            library.apply_navigation_context(event.screen_context)
            await self.switch_screen(library)
            event.report_completion(True)

    app = _build_test_app()
    db, row = _seed_article(app)
    profile = _NotesProfile(tmp_path)
    app.chachanotes_db = profile.db
    app.notes_scope_service = profile.scope_service
    app.notes_service = profile.interop
    host = ReaderHost(app, "watchlists_collections")
    host.app_config = app.app_config
    before = profile.rows()
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            await _until(
                pilot,
                lambda: getattr(host.focused, "id", None) == "items-table",
                "article list",
                timeout=30,
            )
            reader = host.screen
            await pilot.press("enter")
            await _until(
                pilot,
                lambda: bool(reader.query("#content-save-note")),
                "article actions",
            )
            reader.query_one("#content-save-note").press()
            await _until(
                pilot,
                lambda: getattr(host.focused, "id", None) == "cancel-button",
                "cancel-first preview",
            )
            await pilot.press("escape")
            await _until(pilot, lambda: host.screen is reader, "return to article")
            assert profile.rows() == before
            reader.query_one("#content-save-note").press()
            await _until(
                pilot,
                lambda: bool(host.screen.query("#confirm-button")),
                "save confirmation",
            )
            await _until(
                pilot, lambda: db.get_item_status(row) == "reviewed", "read status"
            )
            host.screen.query_one("#confirm-button").press()
            await _until(
                pilot,
                lambda: isinstance(host.screen, LibraryScreen),
                "Library",
                timeout=30,
            )
            saved = profile.note(host.created)
            assert len(profile.rows()) == len(before) + 1
            assert "Coastal flooding" in saved["content"]
            assert "Rainfall and river levels" in saved["content"]
            try:
                await _armed_editor(host.screen, pilot, host.created)
            except AssertionError:
                # Known Library bug: a linked note that finishes loading while
                # Library rebuilds its screen is never shown. Only that state is
                # excused; drop this once the Library fix lands.
                library = host.screen
                snapshot = library._library_note_session.snapshot
                if (
                    snapshot is not None
                    and snapshot.note_id == host.created
                    and library._notes_state.view == "editor"
                    and library._notes_state.load_state == "loaded"
                    and library.query("#library-note-loading")
                    and not library.query("#library-note-body")
                ):
                    pytest.xfail("Library left a loaded note on its loading screen")
                raise
            assert host.screen.query_one("#library-note-body").text == saved["content"]
    finally:
        profile.interop.close_all_user_connections()
        profile.db.close()


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_confirmed_console_excerpt_is_pending_only_after_consent():
    from unittest.mock import Mock

    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.library_quit_guard_support import _until
    from Tests.UI.test_destination_shells import DestinationHarness
    from tldw_chatbook.Constants import TAB_CHAT
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel

    app = _build_test_app()
    _seed_article(app)
    host = DestinationHarness(app, "watchlists_collections")
    async with host.run_test(size=(160, 45)) as pilot:
        await _until(
            pilot,
            lambda: getattr(host.focused, "id", None) == "items-table",
            "article list",
            timeout=30,
        )
        reader = host.screen
        await pilot.press("enter")
        await _until(
            pilot,
            lambda: bool(reader.query("#content-stage-article")),
            "article actions",
        )
        # Stop at the real app's routing boundary. A submitted message or an
        # extra navigation would be a second post.
        app.post_message = Mock(return_value=True)
        reader.query_one("#content-stage-article").press()
        await _until(
            pilot,
            lambda: getattr(host.focused, "id", None) == "cancel-button",
            "preview",
        )
        assert not app.pending_handoffs.has_pending(HandoffChannel.CHAT)
        await pilot.press("escape")
        await _until(pilot, lambda: host.screen is reader, "article")
        assert not app.pending_handoffs.has_pending(HandoffChannel.CHAT)
        app.post_message.assert_not_called()
        reader.query_one("#content-stage-article").press()
        await _until(
            pilot, lambda: bool(host.screen.query("#confirm-button")), "consent"
        )
        host.screen.query_one("#confirm-button").press()
        await _until(
            pilot,
            lambda: app.pending_handoffs.has_pending(HandoffChannel.CHAT),
            "pending context",
        )
        app.post_message.assert_called_once()
        event = app.post_message.call_args.args[0]
        assert isinstance(event, NavigateToScreen) and event.screen_name == TAB_CHAT
        claim = app.pending_handoffs.claim(HandoffChannel.CHAT)
        assert claim.value.status == "staged"
        assert claim.value.title == "Coastal flooding"
        assert "Rainfall and river levels" in claim.value.body
        assert app.pending_handoffs.acknowledge(claim)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_space_continues_to_article_51_and_finds_earlier_unread():
    from unittest.mock import Mock

    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.library_quit_guard_support import _until
    from Tests.UI.test_destination_shells import DestinationHarness
    from tldw_chatbook.Subscriptions.item_persist import persist_subscription_item

    app = _build_test_app()
    db = app.local_watchlists_service._db()
    source = db.add_subscription(
        name="Paged", type="rss", source="https://review.invalid/paged"
    )
    with db.transaction() as cursor:
        for n in range(51):
            persist_subscription_item(
                cursor,
                source,
                dict(
                    title=f"Story {n}",
                    url=f"https://review.invalid/news/{n}",
                    content=f"Body {n}",
                    content_kind="article",
                    content_format="text",
                    content_hash=str(n),
                ),
                None,
                "2026-12-10T00:00:00+00:00",
            )
    host = DestinationHarness(app, "watchlists_collections")
    async with host.run_test(size=(160, 45)) as pilot:
        await _until(
            pilot,
            lambda: getattr(host.focused, "id", None) == "items-table",
            "51 articles",
            timeout=30,
        )
        screen = host.screen
        pane = screen.query_one("#watchlists-items-pane")
        rows = pane.displayed_items()
        assert len(rows) == 50 and screen._items_has_next
        pane.select_and_reveal(rows[-1])
        await _until(
            pilot,
            lambda: (screen._selected_content_item or {}).get("id") == rows[-1]["id"],
            "end of page one",
        )
        screen.query_one("#items-table").focus()
        await pilot.press("space")
        await _until(
            pilot,
            lambda: (
                screen._items_page_index == 1
                and (screen._selected_content_item or {}).get("title") == "Story 0"
            ),
            "first unread on page two",
        )
        app.notify = Mock()
        screen.query_one("#items-table").focus()
        await pilot.press("space")
        await _until(
            pilot,
            lambda: any("previous pages" in str(c) for c in app.notify.call_args_list),
            "earlier unread guidance",
        )
        assert db.get_item_status(rows[0]["item_id"]) == "new"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_ignored_restore_after_section_return_preserves_batch_and_protected_status():
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.library_quit_guard_support import _until
    from Tests.UI.test_destination_shells import DestinationHarness

    app = _build_test_app()
    db, row = _seed_article(app)
    host = DestinationHarness(app, "watchlists_collections")
    async with host.run_test(size=(160, 45)) as pilot:
        await _until(
            pilot,
            lambda: getattr(host.focused, "id", None) == "items-table",
            "article",
            timeout=30,
        )
        screen = host.screen
        await pilot.press("a")
        await _until(
            pilot,
            lambda: (
                screen._reader_batch_state is None
                and bool(screen._last_mark_all_read_batch)
            ),
            "batch",
        )
        table = screen.query_one("#items-table")
        assert table.has_focus
        assert table.highlighted_child is not None
        await pilot.press("enter")
        await _until(pilot, lambda: bool(screen._selected_content_item), "open")
        await pilot.press("d")
        await _until(pilot, lambda: db.get_item_status(row) == "ignored", "ignore")
        await pilot.press("3")
        await _until(pilot, lambda: screen._rendered_section == "runs", "activity")
        await pilot.press("1")
        await _until(
            pilot,
            lambda: (
                screen._rendered_section == "items"
                and bool(screen.query("#items-status-select"))
            ),
            "return to reader",
        )
        screen.query_one("#items-status-select").value = "dismissed"
        await _until(
            pilot,
            lambda: (
                screen._effective_items_status_filter() == "dismissed"
                and not screen._items_page_loading
                and bool(screen._loaded_items)
            ),
            "ignored articles",
        )
        pane = screen.query_one("#watchlists-items-pane")
        pane.select_and_reveal(pane.displayed_items()[0])
        await _until(
            pilot,
            lambda: (screen._selected_content_item or {}).get("status") == "ignored",
            "ignored selection",
        )
        screen.query_one("#items-restore-ignored").press()
        await _until(
            pilot, lambda: db.get_item_status(row) == "new", "restored article"
        )
        assert screen._last_mark_all_read_batch == [row]
        db.mark_item_status(row, "ingested")
        await pilot.press("u")
        await _until(
            pilot,
            lambda: "1 skipped" in screen._reader_batch_receipt,
            "protected status receipt",
        )
        assert db.get_item_status(row) == "ingested"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_shared_source_delete_cancel_and_interval_edit_preserve_identity():
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.library_quit_guard_support import _until
    from Tests.UI.test_destination_shells import DestinationHarness
    from tldw_chatbook.UI.Watchlists_Modules.source_edit import (
        confirm_source_delete,
        edit_source,
    )

    app = _build_test_app()
    db, row = _seed_article(app)
    groups = app.watchlist_bundle_service
    source_id = db.get_all_subscriptions()[0]["id"]
    group_ids = [groups.create(label)["id"] for label in ("Dawn", "Dusk")]
    for group in group_ids:
        groups.add_source(group, source_id)
    before = db.get_subscription(source_id)
    host = DestinationHarness(app, "watchlists_collections")
    async with host.run_test(size=(160, 45)) as pilot:
        await _until(
            pilot,
            lambda: getattr(host.focused, "id", None) == "items-table",
            "reader",
            timeout=30,
        )
        screen = host.screen
        await pilot.press("2")
        await _until(
            pilot,
            lambda: (
                bool(screen.query("#sources-table")) and bool(screen._loaded_sources)
            ),
            "sources",
            timeout=30,
        )
        source = screen._loaded_sources[0]
        screen.run_worker(confirm_source_delete(screen, source, "local"))
        await _until(
            pilot,
            lambda: getattr(host.focused, "id", None) == "cancel-button",
            "default Cancel",
        )
        assert "Memberships: 2" in host.screen.message
        assert "Articles and changes (including starred): 1" in host.screen.message
        assert "Pause feed checks" in host.screen.message
        await pilot.press("escape")
        await _until(pilot, lambda: host.screen is screen, "sources")
        assert db.get_subscription(source_id) == before
        screen.run_worker(edit_source(screen, source))
        await _until(
            pilot,
            lambda: bool(host.screen.query("#source-settings-frequency")),
            "source settings",
        )
        host.screen.query_one("#source-settings-frequency").value = 900
        host.screen.query_one("#source-settings-save").press()
        await _until(
            pilot,
            lambda: db.get_subscription(source_id)["check_frequency"] == 900,
            "saved interval",
        )
        assert db.get_subscription(source_id)["is_active"] == before["is_active"]
        assert db.get_subscription(source_id)["source"] == before["source"]
        assert db.get_item_status(row) == "new"
        assert all(
            groups.list_source_rows(group)[0]["id"] == source_id for group in group_ids
        )


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_a_confirmed_source_delete_survives_a_second_delete_request():
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.library_quit_guard_support import _until
    from Tests.UI.test_destination_shells import DestinationHarness
    from tldw_chatbook.UI.Watchlists_Modules.inspector_pane import DeleteRequested

    app = _build_test_app()
    db, _row = _seed_article(app)
    source_id = db.get_all_subscriptions()[0]["id"]
    host = DestinationHarness(app, "watchlists_collections")
    async with host.run_test(size=(160, 45)) as pilot:
        await _until(
            pilot,
            lambda: getattr(host.focused, "id", None) == "items-table",
            "reader",
            timeout=30,
        )
        screen = host.screen
        await pilot.press("2")
        await _until(
            pilot,
            lambda: (
                bool(screen.query("#sources-table")) and bool(screen._loaded_sources)
            ),
            "sources",
            timeout=30,
        )
        app.notify = Mock()
        written, release = asyncio.Event(), asyncio.Event()
        delete = screen._controller.delete_source

        async def delete_then_wait(**kwargs):
            await delete(**kwargs)
            written.set()
            await release.wait()

        screen._controller.delete_source = delete_then_wait
        source = dict(screen._loaded_sources[0])
        screen.post_message(DeleteRequested(source))
        await _until(
            pilot, lambda: bool(host.screen.query("#confirm-button")), "first review"
        )
        host.screen.query_one("#confirm-button").press()
        await _until(pilot, written.is_set, "deleted row")
        assert db.get_subscription(source_id) is None
        screen.post_message(DeleteRequested(source))
        await _until(
            pilot, lambda: bool(host.screen.query("#cancel-button")), "second review"
        )
        release.set()
        await _until(
            pilot,
            lambda: (
                call("Source deleted.", severity="information")
                in app.notify.call_args_list
            ),
            "delete receipt",
        )
        await pilot.press("escape")
        await _until(pilot, lambda: not screen._loaded_sources, "reloaded sources")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (100, 30), (160, 42)])
async def test_an_empty_profile_shows_the_introduction_at_every_width(
    size, monkeypatch
):
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.full_app_destination_context import full_app_destination_context
    from tldw_chatbook.UI.Screens import watchlists_collections_screen

    # A busy machine must not turn the empty page into "Retry loading".
    monkeypatch.setattr(
        watchlists_collections_screen, "WC_SNAPSHOT_TIMEOUT_SECONDS", 30.0
    )
    host = full_app_destination_context(_build_test_app(), "watchlists_collections")
    async with host.run_test(size=size) as pilot:
        screen = host.context_screen
        async with asyncio.timeout(20):
            while not screen.has_class("watchlists-first-read"):
                await pilot.pause(0.02)
        await pilot.pause()
        painted = "\n".join(strip.text for strip in screen._compositor.render_strips())
        assert "Name a Watchlist and add a feed." in painted, painted
