"""An unchecked Checkbox must not read as checked (TASK-47898).

Textual's ToggleButton draws the same ``X`` on and off and tells them apart by
colour alone; its off colour (``$panel-darken-2`` on ``$panel``) still showed a
dark X, so the first-run wizard's and dialogs' plain ``Checkbox`` rows read
``▐X▌`` when off (lessons-live-verification, TASK-34100.2.6). The app bundle
now paints the off glyph in the button's own fill, a blank box, and keeps the
on glyph in the success tone. Checked against the production bundle, in two
themes, by reading the style the glyph is drawn with.
"""

from __future__ import annotations

import pytest
from textual.app import ComposeResult
from textual.widgets import Checkbox

from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp


class _Harness(ConsolidatedCSSApp):
    CSS_PATH = str(BUNDLED_STYLESHEET)

    def compose(self) -> ComposeResult:
        yield Checkbox("Off row", False, id="off", compact=True)
        yield Checkbox("On row", True, id="on", compact=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("theme", ["textual-dark", "textual-light"])
async def test_off_checkbox_glyph_is_blank_and_on_glyph_shows(theme: str) -> None:
    app = _Harness()
    async with app.run_test(size=(40, 6)) as pilot:
        app.theme = theme
        await pilot.pause()
        off = app.query_one("#off", Checkbox).get_visual_style("toggle--button")
        on = app.query_one("#on", Checkbox).get_visual_style("toggle--button")

    assert off.foreground == off.background, "off glyph must be a blank box"
    assert on.foreground != on.background, "on glyph must be visible"
    assert on.foreground != off.foreground
