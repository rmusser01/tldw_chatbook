"""Watchlists WL05/WL11. Exercise focus and action targets with Pilot."""

import asyncio

import pytest
from textual.widgets import Button, DataTable, Input, Static

from Tests.UI.test_watchlists_source_create_form import _watchlists_host
from Tests.Watchlists.test_watchlists_sources_pane import SourcesPaneHarness
from tldw_chatbook.UI.Watchlists_Modules.sources_pane import (
    EditSourceRequested,
    SourcesPane,
)
from tldw_chatbook.UI.Watchlists_Modules.watchlists_workbench import (
    WatchlistsWorkbench,
)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_delayed_source_mount_preserves_keyboard_and_empty_button_intent(
    monkeypatch,
):
    host = _watchlists_host()
    original = WatchlistsWorkbench.apply_section_view
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hold_sources(self, **kwargs):
        if not kwargs["read_mode"]:
            entered.set()
            await release.wait()
        return await original(self, **kwargs)

    monkeypatch.setattr(WatchlistsWorkbench, "apply_section_view", hold_sources)
    async with host.run_test(size=(120, 40)) as pilot:
        screen = host.app.screen
        for entry in ("keyboard", "pointer", "keyboard"):
            async with asyncio.timeout(20):
                while not screen.query("#wc-empty-create-source"):
                    await pilot.pause(0.05)
            button = screen.query_one("#wc-empty-create-source", Button)
            button.focus()
            await pilot.pause()
            entered.clear()
            release.clear()
            opener = asyncio.create_task(
                pilot.press("n") if entry == "keyboard" else pilot.click(button)
            )
            try:
                await asyncio.wait_for(entered.wait(), timeout=15)
                await asyncio.sleep(0.12)  # Exceed the old 50 ms opening timer.
                assert not screen.query("#sources-create-name")
            finally:
                release.set()
                await opener
            async with asyncio.timeout(20):
                while getattr(host.app.focused, "id", None) != "sources-create-name":
                    await pilot.pause(0.05)
            assert len(screen.query("#sources-create-form")) == 1
            await pilot.press("a")
            assert screen.query_one("#sources-create-name", Input).value == "a"
            await pilot.click("#sources-create-cancel")
            async with asyncio.timeout(20):
                while getattr(host.app.focused, "id", None) != "wc-empty-create-source":
                    await pilot.pause(0.05)
            assert screen.active_section == "items"


class _TargetHarness(SourcesPaneHarness):
    def on_edit_source_requested(self, message: EditSourceRequested) -> None:
        self.captured_messages.append(("edit", message.source))


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_filtered_checked_set_stays_distinct_from_row_actions():
    app = _TargetHarness()
    async with app.run_test(size=(160, 42)) as pilot:
        pane = app.query_one(SourcesPane)
        rows = [
            dict(
                id=f"local:subscription:{i}",
                title=title,
                source_type="rss",
                active=True,
            )
            for i, title in enumerate(("Climate", "News desk", "City desk"), 1)
        ]
        pane.sources = rows
        ids = tuple(row["id"] for row in rows)
        pane.set_authoritative_source_ids(ids)
        await pilot.pause()
        table = pane.query_one("#sources-table", DataTable)
        table.focus()
        await pilot.press("space", "shift+down")
        assert pane.selected_source_ids == frozenset(ids[:2])
        search = pane.query_one("#sources-search-input", Input)
        search.focus()
        await pilot.press("d", "e", "s", "k")
        assert table.row_count == 2
        table.focus()
        await pilot.press("end", "down", "enter")
        assert pane.selected_source["id"] == ids[2]
        status = str(pane.query_one("#sources-selection-status", Static).render())
        assert "2 selected" in status and "1 hidden" in status and "City desk" in status
        assert (
            str(pane.query_one("#sources-check-now-button", Button).label)
            == "Check row"
        )
        assert "2 selected" in str(
            pane.query_one("#sources-create-watchlist-selected", Button).label
        )
        app.captured_messages.clear()
        for action in ("preview", "check-now", "edit"):
            pane.query_one(f"#sources-{action}-button", Button).press()
            await pilot.pause()
        pane.query_one("#sources-create-watchlist-selected", Button).press()
        await pilot.pause()
        assert app.captured_messages == [
            ("preview_requested", rows[2]),
            ("check_now_requested", rows[2]),
            ("edit", rows[2]),
            ("create_watchlist_from_selected_requested", ids[:2]),
        ]
        table.focus()
        await pilot.press("v")
        assert pane.selected_source_ids == frozenset(ids)
        await pilot.press("v")
        assert pane.selected_source_ids == frozenset({ids[0]})
        search.focus()
        await pilot.press("q")
        assert table.row_count == 0
        await pane.recompose()
        await pilot.pause()
        assert "1 selected" in str(
            pane.query_one("#sources-create-watchlist-selected", Button).label
        )
        pane.query_one("#sources-table", DataTable).focus()
        await pilot.press("x")
        assert not pane.selected_source_ids
        assert pane.query_one("#sources-create-watchlist-selected", Button).disabled
