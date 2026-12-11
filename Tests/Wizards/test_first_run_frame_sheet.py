"""TASK-34100.12: the wizard's tier sheet stays off the boot parse and is cheap to load.

The ``setup-frame-*`` rules live in ``screen_modal_setup_frame.tcss``, which
``FirstRunSetupWizard.CSS_PATH`` loads (ADR-097). A push that finds the sheet
unread runs ``App._load_screen_css``, and that restyles every node of every
screen (the Delete receipt measured 5.3-9.3 s with a long transcript mounted,
TASK-33628.5.1) -- a rerun from Settings would pay it. So the wizard parses
the sheet while it is constructed, and nothing outside the wizard can match it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.widgets import Button, Input, Label, OptionList, RadioButton, RadioSet, Static

from Tests.Wizards.provider_step_harness import WizardHost, app_instance, wait_for_step
from tldw_chatbook.css import build_css
from tldw_chatbook.UI.Wizards import first_run_frame_tier as frame_tier
from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state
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


def _drop_the_tier_sheet(stylesheet) -> None:
    if stylesheet.has_source(frame_tier.FRAME_SHEET, ""):
        stylesheet.source.pop((frame_tier.FRAME_SHEET, ""))
        stylesheet.reparse()


@pytest.mark.asyncio
async def test_preloading_the_tier_sheet_reuses_the_parse_cache(monkeypatch):
    """Code review item 5: the preload parses one new sheet, not every sheet.

    ``Stylesheet.reparse`` builds a fresh stylesheet with an empty parse
    cache and re-parses every source (about 138 ms in a minimal host, more
    in the full app, on the first wizard open); ``read`` plus ``parse``
    reuses the cache for the sources already parsed (about 2 ms).
    """
    host = _BusyHost()
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        stylesheet = host.stylesheet
        _drop_the_tier_sheet(stylesheet)
        reparses: list[object] = []
        original = type(stylesheet).reparse

        def counting_reparse(self):
            reparses.append(self)
            return original(self)

        monkeypatch.setattr(type(stylesheet), "reparse", counting_reparse)
        FirstRunSetupWizard(app_instance(), rerun=True)
        assert stylesheet.has_source(frame_tier.FRAME_SHEET, "")
        assert any("setup-frame" in rule.selectors for rule in stylesheet.rules)
        assert reparses == [], "the preload re-parsed every stylesheet source"


@pytest.mark.asyncio
async def test_a_setup_rerun_from_settings_gets_the_tier_rules():
    """Code review item 5: on a rerun (Settings > Diagnostics > Run setup
    again builds ``FirstRunSetupWizard(app, rerun=True)`` inside the running
    app) the preload is the only load of the tier sheet -- the push finds it
    read -- so its rules must apply: at 80x24 the short tier's header row
    shows, the 3-row title is hidden and the bottom row docks."""
    host = _BusyHost()
    async with host.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        _drop_the_tier_sheet(host.stylesheet)
        wizard = FirstRunSetupWizard(app_instance(), rerun=True)
        host.push_screen(wizard)
        for _ in range(50):
            await pilot.pause(0.02)
            if wizard.is_current and wizard.query("SetupWizardContainer"):
                break
        await wait_for_step(pilot, wizard, wizard_state.STEP_WELCOME)
        for _ in range(5):
            await pilot.pause(0.02)
        assert wizard.has_class(frame_tier.SHORT_TIER_CLASS)
        header = wizard.query_one(frame_tier.SetupFrameHeader)
        title = wizard.query_one(".setup-frame-title")
        bottom = wizard.query_one(frame_tier.SetupFrameBottomRow)
        assert header.display and header.region.height == 1
        assert not title.display
        assert bottom.styles.dock == "bottom" and bottom.region.y == 23


def test_every_tier_sheet_rule_names_a_setup_frame_class():
    """Review r1 (B-F7): "nothing outside the wizard can match" as a static
    rule, not a sample. Every selector in the generated sheet carries a
    ``setup-frame-*`` class (so it cannot match a node without one), and the
    next test pins where those classes may be composed."""
    text = Path(frame_tier.FRAME_SHEET).read_text(encoding="utf-8")
    # build_css.py's generated preamble (the bundle's `$ds-*` variables) ends
    # with an empty sentinel rule; the split rules follow it.
    sentinel = ".tldw-agentic-split-preamble-end { }"
    assert sentinel in text
    text = text.split(sentinel, 1)[1]
    selectors: set[str] = set()
    for unit in build_css._split_top_level_units(text):
        selectors |= build_css._unit_selector_set(unit)
    assert len(selectors) >= 15, sorted(selectors)
    unscoped = sorted(s for s in selectors if not re.search(r"\.setup-frame-[\w-]+", s))
    assert unscoped == [], f"tier-sheet selectors with no setup-frame class: {unscoped}"


def test_setup_frame_classes_are_composed_only_by_the_wizard():
    """The ``setup-frame-*`` vocabulary belongs to the first-run wizard: only
    its own modules compose it (``build_css.py`` names the split prefix)."""
    package = Path(__file__).resolve().parents[2] / "tldw_chatbook"
    users = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "setup-frame" in path.read_text(encoding="utf-8", errors="ignore")
    }
    assert users == {
        "UI/Wizards/FirstRunSetupWizard.py",
        "UI/Wizards/first_run_frame_tier.py",
        "UI/Wizards/first_run_summary_step.py",
        "css/build_css.py",
    }


class _SheetFirstHost(WizardHost):
    """The tier sheet parsed BEFORE the bundle: rule order no longer helps it."""

    CSS_PATH = [frame_tier.FRAME_SHEET, WizardHost.CSS_PATH]


@pytest.mark.asyncio
async def test_the_size_note_wins_on_specificity_not_on_sheet_order():
    """Review r1 (F7): the boot ``.setup-size-hint`` rule (height auto, centred)
    and the tier rule for the note (one row, left) used to tie on
    specificity, so only the sheet being read after the bundle made the note
    one row. With the sheet read first, the note must still be one row."""
    draft = wizard_state.SetupDraft(
        version=wizard_state.SETUP_DRAFT_VERSION,
        track=wizard_state.TRACK_QUICK,
        active_step_id=wizard_state.STEP_WELCOME,
        values={wizard_state.STEP_WELCOME: {"track": wizard_state.TRACK_QUICK}},
    )
    wizard = FirstRunSetupWizard(app_instance(), resume_draft=draft)
    host = _SheetFirstHost(wizard)
    async with host.run_test(size=(80, 24)) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_WELCOME)
        for _ in range(5):
            await pilot.pause(0.02)
        sources = [path for path, _ in host.stylesheet.source]
        assert sources.index(frame_tier.FRAME_SHEET) < sources.index(
            WizardHost.CSS_PATH
        ), "precondition: the tier sheet is read before the bundle"
        note = wizard.query_one("#setup-size-hint", Static)
        assert note.styles.text_align == "left"
        assert note.region.height == 1, f"the note wraps to {note.region.height} rows"
