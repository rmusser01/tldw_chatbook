import pytest
from textual.app import App, ComposeResult

from tldw_chatbook.UI.Watchlists_Modules.watchlists_tab_strip import (
    SECTIONS,
    ActivityTabs,
    SectionSelected,
    WatchlistsCentreStatus,
    WatchlistsTabStrip,
)


class _StripApp(App):
    def __init__(self, active="items"):
        super().__init__()
        self._active = active
        self.selected: list[str] = []

    def compose(self) -> ComposeResult:
        yield WatchlistsTabStrip(active_section=self._active, id="wl-tabs")
        if self._active in {"runs", "rules", "notifications", "overview"}:
            yield ActivityTabs(active_section=self._active)

    def on_section_selected(self, message: SectionSelected) -> None:
        self.selected.append(message.section_id)


def test_read_is_the_first_section():
    # Reader-first IA (task-2513): Read leads the strip; Overview closes it.
    assert SECTIONS[0] == ("items", "Read")
    assert SECTIONS[-1] == ("overview", "Overview")
    assert [section_id for section_id, _label in SECTIONS] == [
        "items",
        "sources",
        "runs",
        "rules",
        "notifications",
        "artifacts",
        "overview",
    ]


@pytest.mark.asyncio
async def test_every_section_has_a_tab_inside_activity():
    app = _StripApp(active="runs")
    async with app.run_test():
        for section in (
            "items",
            "sources",
            "runs",
            "rules",
            "notifications",
            "artifacts",
            "overview",
        ):
            assert app.query(f"#wl-tab-{section}"), f"missing tab for {section}"


@pytest.mark.asyncio
async def test_clicking_the_first_tab_posts_section_selected_for_items():
    app = _StripApp(active="sources")
    async with app.run_test() as pilot:
        await pilot.click("#wl-tab-items")
        await pilot.pause()
        assert app.selected == ["items"]


@pytest.mark.asyncio
async def test_clicking_a_tab_posts_section_selected():
    app = _StripApp()
    async with app.run_test() as pilot:
        assert str(app.query_one("#wl-tab-artifacts").label) == "Briefings"
        await pilot.click("#wl-tab-activity")
        await pilot.pause()
        assert app.selected == ["runs"]


@pytest.mark.asyncio
async def test_the_active_tab_is_marked():
    app = _StripApp(active="rules")
    async with app.run_test():
        assert app.query_one("#wl-tab-rules").has_class("is-active")
        assert not app.query_one("#wl-tab-runs").has_class("is-active")


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["items", "runs"])
async def test_the_activity_row_shows_only_on_activity_sections(first):
    class _HeaderApp(App):
        def compose(self) -> ComposeResult:
            yield WatchlistsCentreStatus(first, [])

    app = _HeaderApp()
    async with app.run_test():
        row = app.query_one("#wl-activity-tabs")
        assert row.display is (first == "runs")
        for section, _label in SECTIONS:
            await app.query_one(WatchlistsCentreStatus).show(section, [])
            assert row.display is (
                section in {"runs", "rules", "notifications", "overview"}
            ), section


@pytest.mark.asyncio
async def test_the_strip_is_one_row_tall():
    app = _StripApp()
    async with app.run_test():
        assert app.query_one(WatchlistsTabStrip).styles.height.value == 1
