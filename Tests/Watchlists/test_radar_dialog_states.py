"""Research Radar dialogs under quick, late or interrupted input (TASK-48216)."""

import asyncio
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Select, SelectionList, Static

from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from tldw_chatbook.DB.research_radar import SavedProfile
from tldw_chatbook.Research_Interop.radar import RadarProfile
from tldw_chatbook.UI.Watchlists_Modules import (
    radar_details,
    radar_dialog,
    radar_explore,
    radar_review_dialog,
)
from tldw_chatbook.UI.Watchlists_Modules.inspector_pane import can_preview

pytestmark = [pytest.mark.ui, pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZE = (160, 50)
SAVED = SavedProfile(RadarProfile(query="agents"), 1, False, 86400)
POLICY = SimpleNamespace(require_allowed=lambda **_: True)


class Host(App):
    CSS = """#radar-dialog {width: 96; height: 28;} #radar-scroll {height: 1fr;}
    SelectionList {height: 6;} #radar-results {height: auto;}"""

    def compose(self):
        yield Static("x")


def text(screen, selector):
    return str(screen.query_one(selector, Static).render())


def watch_form(*, rows=(), watchlist=None, saved=None, current=lambda: True):
    source = 1 if saved else None
    return radar_dialog.RadarDialog(
        SimpleNamespace(db=SimpleNamespace(is_memory_db=True)),
        POLICY,
        current,
        "q",
        list(rows),
        source,
        saved,
        [1] if saved else [],
        watchlist,
    )


class BootStyles(ConsolidatedCSSApp):
    """The styles parsed at start-up only, so a dialog must bring its own."""

    CSS_PATH = str(BUNDLED_STYLESHEET)


@pytest.mark.parametrize(
    ("make", "wide"),
    [
        (watch_form, False),
        (watch_form, True),
        (lambda: radar_details.HistoryDialog([], []), True),
    ],
)
async def test_dialogs_load_their_own_styles_on_first_open(make, wide):
    app = BootStyles()
    async with app.run_test(size=(200, 50)) as pilot:
        app.set_class(wide, "-wide-viewport")
        await app.push_screen(make())
        await pilot.pause()
        box = app.screen.query_one("#radar-dialog")
        assert box.region.size == (150 if wide else 96, 28)
        assert box.region.x == (200 - box.region.width) // 2


@pytest.mark.parametrize("name", ["[/]", "[AI] papers"])
async def test_watchlist_names_are_literal(name):
    app = Host()
    async with app.run_test(size=SIZE) as pilot:
        dialog = watch_form(rows=[{"name": name, "id": 7}], watchlist=7)
        await app.push_screen(dialog)
        await pilot.pause()
        select = dialog.query_one("#radar-list", Select)
        assert str(select.query_one("#label", Static).render()) == name
        select.focus()
        await pilot.press("enter")
        await pilot.pause()
        overlay = select.query_one("SelectOverlay")
        shown = "".join(overlay.render_line(i).text for i in range(4))
        assert name in shown


async def test_saved_form_closes_from_under_another_screen(monkeypatch):
    gate = asyncio.Event()

    async def write(*_, **__):
        await gate.wait()
        return 5

    monkeypatch.setattr(radar_dialog, "run_db_off_loop", write)
    monkeypatch.setattr(
        radar_dialog, "RadarStore", lambda _: SimpleNamespace(edit=None)
    )
    app = Host()
    async with app.run_test(size=SIZE) as pilot:
        dialog = watch_form(saved=SAVED)
        await app.push_screen(dialog)
        await pilot.pause()
        assert await dialog.confirm_quit()
        dialog.query_one("#radar-pause", Button).press()
        await pilot.pause()
        assert not await dialog.confirm_quit()
        await app.push_screen(ModalScreen())
        gate.set()
        await pilot.pause(0.1)
        app.pop_screen()
        await pilot.pause(0.3)
        assert dialog not in app.screen_stack


async def test_typing_after_preview_keeps_the_field_in_view():
    app = Host()
    async with app.run_test(size=SIZE) as pilot:
        dialog = watch_form(saved=SAVED)
        await app.push_screen(dialog)
        await pilot.pause()
        dialog.query_one("#radar-query", Input).focus()
        await pilot.pause()
        scroll = dialog.query_one("#radar-scroll")
        scroll.scroll_home(animate=False)
        await pilot.pause()
        dialog.reviewed = dialog._draft()
        await pilot.press("x")
        await pilot.pause(0.2)
        assert dialog.reviewed is None and scroll.scroll_y == 0


async def test_double_press_approves_paid_analysis_once(monkeypatch):
    calls = []
    gate = asyncio.Event()

    async def off_loop(_db, fn, *args, **kwargs):
        if fn is radar_details._read:
            return None, {}, "s", ("", False)
        await gate.wait()
        return fn(*args, **kwargs)

    monkeypatch.setattr(radar_details, "run_db_off_loop", off_loop)
    queue = SimpleNamespace(
        db=SimpleNamespace(is_memory_db=False),
        policy=POLICY,
        enable=lambda *_, **kwargs: calls.append(kwargs),
        summary=lambda _: "s",
    )
    route = SimpleNamespace(endpoint="e", model="m", ready=True)
    app = Host()
    async with app.run_test(size=SIZE) as pilot:
        dialog = radar_details.AnalysisDialog(queue, 1, lambda: True, route, {}, "s")
        await app.push_screen(dialog)
        await pilot.pause()
        button = dialog.query_one("#analysis-revisions", Button)
        button.press()
        button.press()
        await pilot.pause(0.02)
        assert not await dialog.confirm_quit()
        await pilot.press("escape")
        assert app.screen is dialog  # The write in progress keeps it open.
        gate.set()
        await pilot.pause(0.6)
        assert len(calls) == 1


async def test_run_progress_keeps_the_analysis_dialog_current():
    queued = {"id": "local:watchlist_run:7", "status": "queued"}
    running = {"id": "local:watchlist_run:7", "status": "running", "run_id": 7}
    assert radar_details._run_id(queued) == radar_details._run_id(running) == "7"
    assert radar_details._run_id({"run_id": 8}) == "8"
    assert radar_details._run_id(None) is None


async def test_explore_explains_a_replaced_workspace(monkeypatch):
    live = [True]
    row = dict(
        item_id=1,
        title="t",
        url="https://a.b",
        score=1,
        reason="r",
        decision=None,
        seed=False,
        suggestions=(),
        citations=(),
    )

    async def off_loop(_db, fn, *_, **__):
        if "get" in getattr(fn, "__name__", ""):
            return SAVED
        return [SimpleNamespace(**row)] * 2

    monkeypatch.setattr(radar_explore, "run_db_off_loop", off_loop)
    opened = []
    app = Host()
    async with app.run_test(size=SIZE) as pilot:
        dialog = radar_explore.ExploreDialog(
            SimpleNamespace(), 1, lambda: live[0], POLICY, opened.append
        )
        await app.push_screen(dialog)
        await pilot.pause(0.3)
        live[0] = False
        dialog.query_one("#explore-open", Button).press()
        await pilot.pause(0.1)
        assert not opened
        assert [n.message for n in app._notifications] == [
            "Local context changed. Reopen Runs."
        ]


@pytest.mark.parametrize("interrupt", ["escape", "close"])
async def test_accepted_note_is_never_dropped(monkeypatch, interrupt):
    saved, gate = [], asyncio.Event()

    async def accept(_session, _draft, chosen):
        await gate.wait()
        saved.append(chosen)
        return SimpleNamespace(version=2)

    async def nothing(*_):
        return ()

    monkeypatch.setattr(radar_review_dialog.radar_synthesis, "accept", accept)
    monkeypatch.setattr(radar_review_dialog, "rank", lambda *_: [])
    session = SimpleNamespace(
        db=SimpleNamespace(is_memory_db=True),
        source=1,
        policy=POLICY,
        check=lambda: None,
        current=lambda: True,
        workspaces=nothing,
        catalog=nothing,
        validate=nothing,
    )
    app = Host()
    async with app.run_test(size=SIZE) as pilot:
        dialog = radar_review_dialog.ReviewDialog(session)
        await app.push_screen(dialog)
        await pilot.pause(0.3)
        dialog.draft = object()
        additions = dialog.query_one("#review-additions", SelectionList)
        additions.add_options([("one", 0)])
        additions.select_all()
        button = dialog.query_one("#review-accept", Button)
        button.disabled = False
        button.press()
        await pilot.pause(0.1)
        assert text(dialog, "#review-status") == "Saving…"
        assert not await dialog.confirm_quit()
        if interrupt == "escape":
            await pilot.press("escape")
        else:
            dialog.query_one("#review-close", Button).press()
        await pilot.pause(0.1)
        assert app.screen is dialog
        # A changed selection would replace the write, so the form is locked.
        assert dialog.query_one("#radar-scroll").disabled
        gate.set()
        await pilot.pause(0.4)
        assert saved == [[0]]
        assert "note v2" in text(dialog, "#review-status")
        assert not dialog.query_one("#radar-scroll").disabled


async def test_only_ordinary_sources_offer_a_page_preview():
    assert can_preview({"url": "https://example.org/feed"})
    assert not can_preview({"url": "radar:abc"}) and not can_preview(None)
