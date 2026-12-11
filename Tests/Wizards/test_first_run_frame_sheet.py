"""TASK-34100.12: the wizard's tier sheet stays off the boot parse and is cheap to load.

The ``setup-frame-*`` rules live in ``screen_modal_setup_frame.tcss``, which
``FirstRunSetupWizard.CSS_PATH`` loads (ADR-097). A push that finds the sheet
unread runs ``App._load_screen_css``, and that restyles every node of every
screen (the Delete receipt measured 5.3-9.3 s with a long transcript mounted,
TASK-33628.5.1) -- a rerun from Settings would pay it. So the wizard parses
the sheet while it is constructed, and nothing outside the wizard can match it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.widgets import Button, Input, Label, OptionList, RadioButton, RadioSet, Static

from Tests.Wizards.provider_step_harness import app_instance
from tldw_chatbook.css import build_css
from tldw_chatbook.UI.Wizards import first_run_frame_tier as frame_tier
from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import FirstRunSetupWizard

pytestmark = pytest.mark.bootstrap_profile

_CSS = Path(__file__).resolve().parents[2] / "tldw_chatbook/css"


class _BusyHost(App):
    """An app with the real bundle and a spread of widget types mounted."""

    CSS_PATH = str(_CSS / "tldw_cli_modular.tcss")

    def compose(self) -> ComposeResult:
        with Vertical(classes="wizard-container"):
            yield Label("Title", classes="wizard-title")
            with Horizontal(classes="wizard-navigation setup-navigation"):
                yield Button("← Back", id="wizard-back")
                yield Button("Next →", id="wizard-next", variant="primary")
            with Container(classes="wizard-steps-container"):
                yield Static("hints", classes="setup-key-hints")
                yield Static("note", classes="setup-size-hint")
                with RadioSet(classes="setup-choice-list"):
                    yield RadioButton("Quick setup")
                    yield RadioButton("Full setup")
                yield OptionList("a", "b", id="setup-provider-choice")
                yield Input(placeholder="key")


def test_the_tier_rules_are_split_off_the_boot_bundle():
    """Every `setup-frame-*` rule is in the wizard's sheet, none in the bundle."""
    bundle = (_CSS / "tldw_cli_modular.tcss").read_text(encoding="utf-8")
    sheet = Path(frame_tier.FRAME_SHEET)
    assert sheet.name in build_css.MODAL_OWNED_SPLIT_SHEETS
    assert FirstRunSetupWizard.CSS_PATH == frame_tier.FRAME_SHEET
    assert "setup-frame" not in bundle
    text = sheet.read_text(encoding="utf-8")
    for token in (
        ".setup-frame-bottom",
        ".setup-frame-header",
        "FirstRunSetupWizard.setup-frame-short",
        "FirstRunSetupWizard.setup-frame-tall",
    ):
        assert token in text, token


@pytest.mark.asyncio
async def test_preloading_the_tier_sheet_restyles_no_mounted_node():
    """Nothing outside the wizard matches the sheet, so skipping the restyle is safe."""
    host = _BusyHost()
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        stylesheet = host.stylesheet
        if stylesheet.has_source(frame_tier.FRAME_SHEET, ""):
            stylesheet.source.pop((frame_tier.FRAME_SHEET, ""))
            stylesheet.reparse()

        def styles() -> dict[int, str]:
            return {id(node): node.styles.css for node in host.screen.walk_children()}

        before = styles()
        assert len(before) > 10
        frame_tier.preload_frame_sheet(host.screen)
        assert stylesheet.has_source(frame_tier.FRAME_SHEET, "")
        assert any("setup-frame" in rule.selectors for rule in stylesheet.rules)
        stylesheet.update(host)
        assert styles() == before


@pytest.mark.asyncio
async def test_pushing_the_wizard_does_not_restyle_the_whole_app(monkeypatch):
    """Built inside the running app, the wizard's push finds its sheet parsed."""
    host = _BusyHost()
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        stylesheet = host.stylesheet
        if stylesheet.has_source(frame_tier.FRAME_SHEET, ""):
            stylesheet.source.pop((frame_tier.FRAME_SHEET, ""))
            stylesheet.reparse()
        wizard = FirstRunSetupWizard(app_instance())
        updates: list[object] = []
        original = type(stylesheet).update

        def counting_update(self, root, animate=False):
            updates.append(root)
            return original(self, root, animate=animate)

        monkeypatch.setattr(type(stylesheet), "update", counting_update)
        host._load_screen_css(wizard)
        assert updates == [], (
            "pushing the wizard restyled the whole app to load its tier sheet"
        )
