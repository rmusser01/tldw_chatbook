"""ADR-402 return paths with real SQLite rows and application stylesheets."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import pytest

from Tests.UI.app_factory import _build_test_app
from Tests.UI.library_quit_guard_support import _until
from Tests.UI.test_destination_shells import APP_STYLESHEETS, DestinationHarness

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


class _Reader(DestinationHarness):
    CSS_PATH = list(APP_STYLESHEETS)


def _seed_reader():
    """Store one late story and a second published later but received earlier."""
    app = _build_test_app()
    db = app.local_watchlists_service._db()
    source = db.add_subscription(
        name="Return", type="rss", source="https://return.invalid/rss"
    )
    midnight = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    boundary = midnight - timedelta(days=12)
    ids = []
    with db.transaction() as cursor:
        for title, published, arrived in (
            ("March analysis", midnight - timedelta(days=90), boundary),
            (
                "Current report",
                midnight - timedelta(days=15),
                boundary - timedelta(seconds=1),
            ),
        ):
            ids.append(
                cursor.execute(
                    """INSERT INTO subscription_items
                    (subscription_id, url, title, content, published_date, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        source,
                        f"https://return.invalid/{len(ids)}",
                        title,
                        "Article text. " * 150,
                        published.isoformat(),
                        arrived.isoformat(),
                    ),
                ).lastrowid
            )
    return _Reader(app, "watchlists_collections"), db, ids, boundary


async def _focus(pilot, host, widget_id):
    await _until(
        pilot,
        lambda: getattr(host.focused, "id", None) == widget_id,
        widget_id,
        timeout=30,
    )
    await pilot.pause()


async def test_compact_keyboard_pointer_return_and_threshold_preference():
    host, db, ids, _ = _seed_reader()
    async with host.run_test(size=(100, 30)) as pilot:
        await _focus(pilot, host, "items-table")
        screen = host.screen
        assert Path(sys.modules[type(screen).__module__].__file__).is_relative_to(
            Path.cwd()
        )
        table = host.focused
        preference = screen.region_layout
        assert screen.has_class("wl-single")
        assert table.region.height > 0
        assert screen.query_one("#wl-scope").region.width > 0
        assert db.get_item_status(ids[1]) == "new"
        await pilot.press("enter")
        await _focus(pilot, host, "content-body-scroll")
        assert screen._selected_content_item["title"] == "Current report"
        await pilot.press("escape")
        await _focus(pilot, host, "items-table")
        assert host.focused is table
        assert table.highlighted_child.item_id_key.endswith(f":{ids[1]}")

        for width in (101, 100, 101, 104, 105, 120, 100, 80):
            await pilot.resize_terminal(width, 24 if width == 80 else 30)
            await pilot.pause()
            assert screen.region_layout == preference
            if width <= 100:
                assert screen.has_class("wl-single")
            elif width == 120:
                assert not screen.has_class("wl-single")

        table = screen.query_one("#items-table")
        assert table.region.height > 0
        first = next(row for row in table.children if getattr(row, "item_id_key", None))
        assert await pilot.click(first, offset=(1, 0))
        await _focus(pilot, host, "content-body-scroll")
        assert screen._selected_content_item["title"] == "Current report"
        assert await pilot.click("#wl-back")
        await _focus(pilot, host, "items-table")
        assert host.focused.highlighted_child.item_id_key.endswith(f":{ids[1]}")
        assert screen.region_layout == preference


async def test_arrival_date_late_publication_missing_anchor_and_backend_reset():
    host, db, ids, boundary = _seed_reader()
    async with host.run_test(size=(160, 50)) as pilot:
        await _focus(pilot, host, "items-table")
        screen = host.screen
        screen.query_one("#items-status-select").value = "arrivals"
        await _until(
            pilot,
            lambda: screen._items_snapshot is not None
            and "arrived_since" in screen._items_snapshot.query.as_kwargs()
            and not screen._items_page_loading,
            "Arrival preset",
            timeout=30,
        )
        assert len(screen._loaded_items) == 2
        date = screen.query_one("#items-arrived-since")
        date.focus()
        await pilot.press(*"2026-02-31", "enter")
        assert screen._arrival_floor is None
        assert len(screen._loaded_items) == 2
        date.value = ""
        await pilot.press(*boundary.date().isoformat(), "enter")
        await _until(
            pilot,
            lambda: len(screen._loaded_items) == 1 and not screen._items_page_loading,
            "Inclusive UTC arrival boundary",
            timeout=30,
        )
        assert screen._arrival_floor == boundary.isoformat()
        assert screen._loaded_items[0]["title"] == "March analysis"
        assert db.get_item_status(ids[0]) == "new"
        await pilot.pause()
        row = next(
            row
            for row in screen.query_one("#items-table").children
            if getattr(row, "item_id_key", None)
        )
        assert await pilot.click(row, offset=(1, 0))
        await _until(
            pilot,
            lambda: bool(screen._selected_content_item),
            "Open late article",
            timeout=30,
        )
        assert screen._selected_content_item["title"] == "March analysis"
        await _until(
            pilot,
            lambda: db.get_item_status(ids[0]) == "reviewed",
            "Mark read on open",
            timeout=30,
        )
        screen._capture_items_view_state()
        assert screen._items_view_anchor_id.endswith(f":{ids[0]}")
        db.mark_item_status(ids[0], "ignored")
        assert await screen._replace_items_snapshot(reason="refresh")
        screen._restore_items_view_state()
        await pilot.pause()
        assert not screen._loaded_items
        assert screen._items_view_anchor_id is None
        missing_anchor_selection = screen._selected_content_item
        assert db.get_item_status(ids[1]) == "new"

        screen.runtime_backend = "server"
        await _until(
            pilot,
            lambda: screen._read_recovery_active,
            "Server reader unavailable",
            timeout=30,
        )
        assert screen._arrival_floor is None
        assert screen._items_snapshot is None
        assert screen._selected_content_item is None
        screen.runtime_backend = "local"
        await _until(
            pilot,
            lambda: screen._items_snapshot is not None
            and not screen._items_page_loading,
            "Fresh local reader",
            timeout=30,
        )
        assert "arrived_since" not in screen._items_snapshot.query.as_kwargs()
        assert [item["title"] for item in screen._loaded_items] == ["Current report"]
        assert db.get_item_status(ids[1]) == "new"
        assert missing_anchor_selection is None


async def test_read_focus_search_and_source_summary_without_colour():
    host, _, _, _ = _seed_reader()
    async with host.run_test(size=(80, 24)) as pilot:
        await _focus(pilot, host, "items-table")
        screen = host.screen

        def visible():
            return "\n".join(strip.text for strip in screen._compositor.render_strips())

        for theme in ("textual-light", "textual-dark"):
            host.theme = theme
            await pilot.pause()
            # Discard every style, including the list's highlighted background.
            painted = visible()
            assert "List · Enter open" in painted and "> ● Unread" in painted, painted

        await pilot.press("?")
        await _focus(pilot, host, "workbench-help-scroll")
        await pilot.press("escape")
        await _focus(pilot, host, "items-table")
        await pilot.press("/", "n", "d", "s", "?")
        search = screen.query_one("#items-search-input")
        assert search.value == "nds?" and host.focused is search
        await _until(
            pilot,
            lambda: "Clear search" in visible() and not screen._items_page_loading,
            "no hits",
            timeout=30,
        )
        assert await pilot.click("#items-clear-search")
        await _until(
            pilot,
            lambda: bool(screen._loaded_items) and not search.value,
            "cleared query",
            timeout=30,
        )
        assert host.focused is search
        screen._tree_all_source_rows = []
        screen._apply_local_wc_snapshot((), 0, True)
        await _until(
            pilot,
            lambda: bool(screen.query("#wl-retry-summary")),
            "retry summary",
            timeout=30,
        )
        assert not screen.has_class("wl-no-sources")
        assert "No Watchlists sources" not in visible()
        assert "Articles loaded" in visible()
        assert await pilot.click("#wl-retry-summary")
        await _until(
            pilot,
            lambda: bool(screen._tree_all_source_rows)
            and not screen.query("#wl-retry-summary"),
            "recovered summary",
            timeout=30,
        )
