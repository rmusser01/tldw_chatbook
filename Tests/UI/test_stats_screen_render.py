"""Stats screen render regression test.

The section helpers used to build detached ``Grid``/``Container`` widgets and
``.mount()`` children into them before the container itself was mounted —
current Textual raises ``MountError`` for that, so the screen rendered only
the first section label and nothing else. This mounts the real screen against
a real (file-backed — the load worker runs on a thread) ChaChaNotes DB and
asserts stat cards actually appear.
"""

from pathlib import Path

import pytest
from textual.app import App

import tldw_chatbook
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Screens.stats_screen import StatCard, StatsScreen

_APP_CSS = str(Path(tldw_chatbook.__file__).parent / "css" / "tldw_cli_modular.tcss")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_stats_screen_renders_stat_cards_with_real_db(tmp_path):
    """The mounted screen lays out visible StatCards under the real app CSS."""
    db = CharactersRAGDB(tmp_path / "stats.db", client_id="test-client")
    conversation = db.add_conversation({"title": "Languages", "character_id": None})
    for content in ("你好世界", "👩🏽‍💻"):
        db.add_message(
            {"conversation_id": conversation, "sender": "user", "content": content}
        )

    class HostApp(App):
        # Real stylesheet: the cards once rendered but clipped their value
        # labels to zero height under the app CSS, which a bare App misses.
        CSS_PATH = _APP_CSS

        def __init__(self):
            super().__init__()
            self.chachanotes_db = db
            self.notes_service = None

        async def on_mount(self):
            await self.push_screen(StatsScreen(self))

    app = HostApp()
    async with app.run_test(size=(120, 60)) as pilot:
        # Wait for the load worker AND a layout pass over the mounted cards:
        # widgets exist in the DOM before layout assigns them regions.
        laid_out = False
        for _ in range(50):
            await pilot.pause(0.1)
            values = list(app.screen.query(".stat-card-value"))
            if values and values[0].region.height > 0:
                laid_out = True
                break

        assert list(app.screen.query(StatCard)), (
            "no StatCard widgets rendered after statistics load"
        )
        assert not list(app.screen.query(".error-container"))
        assert laid_out, "stat card value label never laid out (clipped?)"
        emoji_card = next(
            card for card in app.screen.query(StatCard) if card.title == "Emoji Usage"
        )
        assert emoji_card.value == "50.0%"
        assert emoji_card.subtitle == "Favorites: 👩🏽‍💻"


def test_one_statistics_result_schedules_one_display_rebuild():
    """tier-2 review S19 P3: `_apply_statistics_result` wrote three reactives
    in sequence and each watcher queued its own
    `call_after_refresh(refresh_stats_display)` -- and `call_after_refresh`
    does not coalesce, so one worker result rebuilt the whole stats pane
    (`remove_children()` + a full remount) several times over.

    Runs without an app: the reactive watchers are stubbed, so nothing here
    needs a mounted screen.
    """
    from types import SimpleNamespace

    screen = StatsScreen(SimpleNamespace())
    fired: list[str] = []
    screen.watch_stats_data = lambda value: fired.append("stats_data")
    screen.watch_error_message = lambda value: fired.append("error_message")
    screen.watch_is_loading = lambda value: fired.append("is_loading")

    screen._apply_statistics_result({"total_conversations": 1}, None)

    assert fired == [], fired
    assert screen.stats_data == {"total_conversations": 1}
    assert screen.error_message is None
    assert screen.is_loading is False
