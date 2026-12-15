"""TASK-34100.12 slice (a): the first-run wizard's frame fits the terminal.

Review findings a11y-01 (the frame took 15 of 24 rows at 80x24), a11y-02
(Welcome opened scrolled past its heading; focus centred), a11y-03 (the
small-terminal note covered the key hints), a11y-04 (large terminals left
Next 30+ rows below the content) and gap-08 (a resize left the field being
typed in off screen).

Every walk iterates the active-track registry (``active_step_ids``), never a
hard-coded step list, so ADR-217's track changes keep these honest. The real
app stylesheet and the wizard's own sheet load through ``WizardHost`` and the
wizard's ``CSS_PATH``. Each test was RED on dev de1e1eca1b except the
standing guards, which pass there by design: the 120x40 and 200x60 rows of
the size matrix, Welcome at 100x30, the keyword guard, the 120x40 guards and
Provider's first paint at 100x30 (Implementation Notes record the failures).
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

import pytest
from textual.color import Color
from textual.geometry import Region
from textual.widget import Widget
from textual.widgets import Button, Input, OptionList, Static

from Tests.Wizards.provider_step_harness import (
    WizardHost,
    app_instance,
    click_provider_row,
    current_step,
    key_input,
    pick_provider,
    wait_for_step,
    wait_until,
)
from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state
from tldw_chatbook.UI.Wizards.first_run_frame_tier import control_group
from tldw_chatbook.UI.Wizards.first_run_summary_step import attention_first
from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import (
    SUMMARY_KEY_HINTS,
    FirstRunSetupWizard,
    ProviderChoiceList,
    SetupWizardContainer,
)
from tldw_chatbook.Utils import local_stt_providers, optional_deps

pytestmark = pytest.mark.bootstrap_profile

TRACKS = (wizard_state.TRACK_QUICK, wizard_state.TRACK_FULL)
FIT_SIZES = ((80, 24), (100, 30), (120, 40), (200, 60))
WELCOME_HINTS = "Enter / Ctrl+N next · Ctrl+B back · Esc skip setup"
STEP_HINTS = "Enter / Ctrl+N next · Ctrl+B back · Esc exit setup"
_GLYPHS = ("✓", "✗", "–", "!")

#: Blank rows allowed between a step's last painted row and the nav bar in
#: the tall tier, on every step of both tracks (review r2 R2-3/F2,
#: coordinator ruling B: the panel sizes to its step, so Next sits right
#: under the content; a fixed 50-row panel left 23-31 here at 260x70).
#: Provider reaches it with nothing picked: one of its two rows is the
#: horizontal-scrollbar row Textual adds to a stable-gutter step's auto
#: height, which stays (re-review 3, item 3; see ``_wizards.tcss``).
CONTENT_NAV_GAP_MAX = 2

#: The Model list's tall-tier cap (``_wizards.tcss``): 18 rows, against 7
#: in the regular tier, with the whole Model step still in the panel.
TALL_MODEL_LIST_ROWS = 18

#: Providers whose own section differs (review r2 R2-2): a cloud key box, two
#: local servers' address and "Check again" rows, and Azure's extra fields.
TALL_TIER_PROVIDERS = ("openai", "llama_cpp", "ollama", "azure")


def _dev_list_rows(terminal_rows: int) -> int:
    """The provider list's height on dev: ``40vh`` (20, 24, 28 at 50/60/70)."""
    return -(-terminal_rows * 2 // 5)


def _wizard(track: str, step_id: str = wizard_state.STEP_WELCOME) -> FirstRunSetupWizard:
    draft = wizard_state.SetupDraft(
        version=wizard_state.SETUP_DRAFT_VERSION,
        track=track,
        active_step_id=step_id,
        values={wizard_state.STEP_WELCOME: {"track": track}},
    )
    return FirstRunSetupWizard(app_instance(), resume_draft=draft)


@asynccontextmanager
async def _opened(
    track: str, size: tuple[int, int], step_id: str = wizard_state.STEP_WELCOME
) -> AsyncIterator[tuple[object, FirstRunSetupWizard]]:
    wizard = _wizard(track, step_id)
    app = WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await wait_for_step(pilot, wizard, step_id)
        await _settle(pilot)
        yield pilot, wizard


async def _settle(pilot, rounds: int = 6) -> None:
    for _ in range(rounds):
        await pilot.pause(0.02)
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()


async def _show(pilot, wizard: FirstRunSetupWizard, step_id: str) -> None:
    container = wizard.query_one(SetupWizardContainer)
    index = container._step_index_for_id(step_id)
    assert index is not None, step_id
    if container.current_step != index:
        container.show_step(index)
    await wait_for_step(pilot, wizard, step_id)
    await _settle(pilot)


def _painted(wizard: FirstRunSetupWizard) -> list[str]:
    return [strip.text for strip in wizard._compositor.render_strips()]


def _row_text(wizard: FirstRunSetupWizard, y: int) -> str:
    rows = _painted(wizard)
    return rows[y] if 0 <= y < len(rows) else ""


def _expected_hints(step) -> str:
    step_id = step.config.id
    if step_id == wizard_state.STEP_SUMMARY:
        return SUMMARY_KEY_HINTS
    if step_id == wizard_state.STEP_WELCOME:
        return WELCOME_HINTS
    return getattr(step, "KEY_HINTS", "") or STEP_HINTS


def _visible_region(widget: Widget) -> Region:
    """The part of ``widget`` the compositor actually paints."""
    return widget.screen.find_widget(widget).visible_region


def _fully_visible(widget: Widget) -> bool:
    region = widget.region
    if region.height <= 0 or region.width <= 0:
        return False
    return _visible_region(widget) == region


def _highlighted_row(choices: OptionList) -> Region | None:
    """The screen region of ``choices``'s highlighted option, or ``None``.

    Reads OptionList's own line map (the one ``scroll_to_highlight`` uses).
    """
    index = choices.highlighted
    if index is None:
        return None
    choices._update_lines()
    line = choices._index_to_line[index]
    content = choices.content_region
    return Region(
        content.x,
        content.y + line - int(choices.scroll_y),
        content.width,
        choices._heights[index],
    )


def _assert_focus_visible(wizard: FirstRunSetupWizard, where: str) -> None:
    focused = wizard.app.focused
    assert focused is not None, f"{where}: nothing has focus"
    assert focused.screen is wizard, f"{where}: focus left the wizard"
    _container, step = current_step(wizard)
    screen = Region(0, 0, *wizard.size)
    if step not in focused.ancestors:
        assert screen.contains_region(focused.region), (
            f"{where}: focused {focused!r} at {focused.region} is off screen"
        )
        return
    if isinstance(focused, ProviderChoiceList) and focused.highlighted is not None:
        # The provider list keeps its highlighted row on screen (moving the
        # highlight scrolls the step too), so what must show is that row
        # (review r1 g09v-1: revealing the whole list scrolled Provider's
        # heading away at 100x30).
        row = _highlighted_row(focused)
        assert row is not None and step.region.contains_region(row), (
            f"{where}: the highlighted row {row} of {focused!r} is outside the "
            f"step viewport {step.region}"
        )
        assert _visible_region(focused).contains_region(row), (
            f"{where}: the highlighted row {row} of {focused!r} is not painted"
        )
        return
    assert step.region.contains_region(focused.region) and _fully_visible(focused), (
        f"{where}: focused {focused!r} at {focused.region} is outside the "
        f"step viewport {step.region}"
    )


def _text_attributes(wizard: FirstRunSetupWizard, widget: Widget) -> set[str]:
    """The non-colour text attributes painted on ``widget``'s first row.

    The row goes through the app's own line filters, so under ``NO_COLOR``
    this is what a no-colour terminal shows.
    """
    line = wizard._compositor.render_strips()[widget.region.y]
    for line_filter in wizard.app.get_line_filters():
        line = line.apply_filter(line_filter, Color(0, 0, 0))
    attributes: set[str] = set()
    x = 0
    for segment in line:
        end = x + segment.cell_length
        if segment.style and x < widget.region.right and end > widget.region.x:
            for name in ("bold", "underline", "reverse", "italic"):
                if getattr(segment.style, name):
                    attributes.add(name)
        x = end
    return attributes


def _last_content_row(wizard: FirstRunSetupWizard, step: Widget) -> int:
    """The last screen row inside ``step``'s viewport that paints any text."""
    region = step.region
    painted = _painted(wizard)
    last = region.y
    for y in range(region.y, min(region.bottom, len(painted))):
        if painted[y][region.x : region.right].strip(" │▁▂▃▄▅▆▇█▔"):
            last = y
    return last


def _keyword(label: str) -> str:
    """The words a choice label leads with, before ' — ', ' · ' or ' ('."""
    keyword = label.strip()
    for cut in (" — ", " · ", " ("):
        keyword = keyword.split(cut)[0]
    return keyword.strip()


def _assert_hints_whole(wizard: FirstRunSetupWizard, step, where: str) -> None:
    hints = wizard.query_one("#setup-key-hints", Static)
    expected = _expected_hints(step)
    assert str(hints.render()) == expected, where
    assert hints.region.height == 1 and _fully_visible(hints), (
        f"{where}: the key hints are not painted (region {hints.region})"
    )
    assert expected in _row_text(wizard, hints.region.y), (
        f"{where}: the hint row reads {_row_text(wizard, hints.region.y)!r}, "
        f"not the whole {expected!r}"
    )


def _assert_nav_on_screen(wizard: FirstRunSetupWizard, where: str) -> None:
    for button_id in ("#wizard-back", "#wizard-next"):
        button = wizard.query_one(button_id, Button)
        if not button.display:
            continue
        assert _fully_visible(button), (
            f"{where}: {button_id} at {button.region} is not on screen"
        )


def _summary_visible_rows(wizard: FirstRunSetupWizard, step) -> list[str]:
    """Every painted row of the read-back above the docked exits.

    A long read-back line (Tools) wraps onto several rows; each counts here.
    """
    rows = step.query_one("#setup-summary-rows", Static)
    actions = step.query_one(".setup-summary-actions")
    visible = _visible_region(rows)
    bottom = min(visible.bottom, actions.region.y)
    painted = _painted(wizard)
    return [
        painted[y][rows.region.x : rows.region.right].strip()
        for y in range(visible.y, bottom)
    ]


def _summary_visible_lines(wizard: FirstRunSetupWizard, step) -> list[str]:
    """The read-back lines whose first row is painted inside the viewport."""
    return [
        text
        for text in _summary_visible_rows(wizard, step)
        if text.startswith(_GLYPHS)
    ]


def _summary_exits(step) -> list[Button]:
    return [
        button
        for button in step.query(Button)
        if (button.id or "").startswith("setup-exit")
    ]


# -- the size matrix -------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("size", FIT_SIZES, ids=lambda size: f"{size[0]}x{size[1]}")
async def test_every_step_fits_with_hints_focus_and_nav_on_screen(track, size):
    """AC#1/#2/#3: per size, track and step -- the whole hint variant, the
    focused control inside the step viewport, and the nav buttons on screen."""
    async with _opened(track, size) as (pilot, wizard):
        for step_id in wizard_state.active_step_ids(track, key_entered=False):
            await _show(pilot, wizard, step_id)
            _container, step = current_step(wizard)
            where = f"{size[0]}x{size[1]} {track} {step_id}"
            _assert_hints_whole(wizard, step, where)
            _assert_focus_visible(wizard, where)
            _assert_nav_on_screen(wizard, where)


# -- AC#1: the short tier --------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("track", TRACKS)
async def test_short_tier_gives_each_step_about_nineteen_rows_at_80x24(track):
    """AC#1: a one-row header, a one-row nav, no outer border."""
    async with _opened(track, (80, 24)) as (pilot, wizard):
        container = wizard.query_one(SetupWizardContainer)
        for step_id in wizard_state.active_step_ids(track, key_entered=False):
            await _show(pilot, wizard, step_id)
            _container, step = current_step(wizard)
            floor = 18 if step_id == wizard_state.STEP_WELCOME else 19
            assert step.region.height >= floor, (
                f"{track} {step_id}: the step viewport is {step.region.height} "
                f"rows at 80x24 (want {floor}+)"
            )
            nav = container.query_one(".wizard-navigation")
            assert nav.region.height == 1, f"{step_id}: nav is {nav.region.height} rows"
        assert container.region.y == 0 and container.styles.border_top[0] in (
            "",
            "none",
        ), "the short tier drops the outer border"


@pytest.mark.asyncio
async def test_short_tier_header_keeps_the_step_name_and_every_attention_mark():
    """AC#1: title and tracker share one row built from the tracker items."""
    async with _opened(wizard_state.TRACK_QUICK, (80, 24)) as (pilot, wizard):
        container = wizard.query_one(SetupWizardContainer)
        await _show(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _show(pilot, wizard, wizard_state.STEP_MODEL)
        await _show(pilot, wizard, wizard_state.STEP_VOICE)
        from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import SetupWizardProgress

        items = container.query_one(".wizard-progress", SetupWizardProgress).items
        attention = [item for item in items if item.state == "attention"]
        assert attention, "the walk should leave Provider/Model needing attention"
        header_row = _row_text(wizard, 0)
        assert "Set up tldw chatbook" in header_row
        assert "Voice" in header_row, header_row
        assert header_row.count("!") == len(attention), header_row
        # The 3-row title and the 4-row tracker are not painted in this tier.
        title = container.query_one(".wizard-title")
        progress = container.query_one(".wizard-progress")
        assert not title.display or title.region.height == 0
        assert not progress.display or progress.region.height == 0
        _container, step = current_step(wizard)
        assert step.region.y == 1, "the step viewport starts under the one header row"


#: The optional-extra modules the wizard's own probes look for
#: (``embeddings_rag_deps_installed``, ``parakeet_onnx_deps_installed``,
#: ``installed_local_providers``). numpy is left out: it is a base dependency.
_OPTIONAL_EXTRA_MODULES = tuple(
    sorted(
        {
            name
            for name in optional_deps.EMBEDDINGS_RAG_REQUIRED_MODULES
            if name != "numpy"
        }
        | {"onnx_asr"}
        | {
            name
            for names in local_stt_providers.LOCAL_PROVIDER_MODULES.values()
            for name in names
        }
    )
)


@pytest.fixture(params=("extras-present", "extras-missing"))
def optional_extras(request, monkeypatch) -> bool:
    """Run a test with the optional extras installed, then without.

    CI's dev-smoke lane installs the base dependencies only, where the Search
    row reads "…automatic search would use keyword search: the optional
    search extras aren't installed" and wraps at 80 and 100 columns; a local venv
    with every extra names the embedding model on one row instead (queue run
    49138950785 failed both Summary fit tests that passed locally). Missing:
    those modules are blocked in ``sys.modules``, so the real probes run and
    find nothing, as on CI. Present: the probes are patched at their source,
    since CI cannot import the packages.

    Returns:
        True for the extras-present run.
    """
    present = request.param == "extras-present"
    if present:
        monkeypatch.setattr(optional_deps, "embeddings_rag_deps_installed", lambda: True)
        monkeypatch.setattr(optional_deps, "parakeet_onnx_deps_installed", lambda: True)
        everything_here = tuple(
            provider
            for provider in local_stt_providers.LOCAL_STT_PROVIDERS
            if provider not in local_stt_providers.DARWIN_ONLY_PROVIDERS
            or sys.platform == "darwin"
        )
        monkeypatch.setattr(
            local_stt_providers, "installed_local_providers", lambda: everything_here
        )
    else:
        for name in _OPTIONAL_EXTRA_MODULES:
            monkeypatch.setitem(sys.modules, name, None)
        assert not optional_deps.embeddings_rag_deps_installed()
        assert not optional_deps.parakeet_onnx_deps_installed()
        assert local_stt_providers.installed_local_providers() == ()
    return present


def _assert_read_back_right_under_its_heading(step: Widget, where: str) -> None:
    """Below 40 rows no blank row sits above the read-back (CI extras round).

    It starts on the row under the title, or under the Quick track's
    defaults note; Full's note stays empty and takes no row. The short tier
    used to keep a blank row under each, and Full's empty note took one: the
    blank rows that put the eighth line off screen without the search extras.
    """
    title = step.query_one(".setup-frame-summary-title", Static)
    note = step.query_one("#setup-summary-defaults-note", Static)
    rows = step.query_one("#setup-summary-rows", Static)
    if not str(note.render()).strip():
        assert note.region.height == 0, (
            f"{where}: the empty defaults note takes rows at {note.region}"
        )
    above = title
    if note.region.height:
        assert note.region.y == title.region.bottom, (
            f"{where}: a blank row sits under the title {title.region}, above "
            f"the defaults note {note.region}"
        )
        above = note
    assert rows.region.y == above.region.bottom, (
        f"{where}: a blank row sits between {above.region} and the "
        f"read-back {rows.region}"
    )


@asynccontextmanager
async def _summary_with_every_exit(
    track: str, size: tuple[int, int]
) -> AsyncIterator[tuple[FirstRunSetupWizard, Widget]]:
    """The Summary at ``size``: its five exits on screen, nothing blank
    above the read-back, and the ✗ Provider line in view."""
    async with _opened(track, size) as (pilot, wizard):
        await _show(pilot, wizard, wizard_state.STEP_SUMMARY)
        _container, step = current_step(wizard)
        rows = step.query_one("#setup-summary-rows", Static)
        await wait_until(pilot, lambda: bool(str(rows.render()).strip()))
        await _settle(pilot)
        exits = _summary_exits(step)
        assert len(exits) == 5
        for button in exits:
            assert _fully_visible(button) and step.region.contains_region(
                button.region
            ), f"{size} {track}: {button.id} at {button.region} is not on screen"
        _assert_read_back_right_under_its_heading(step, f"{size} {track}")
        lines = _summary_visible_lines(wizard, step)
        # Provider's ✗ line is first in build order too, so this reads that
        # the line shows, not the sort (test_summary_lines_put_attention_
        # first_at_every_size pins the order).
        assert lines and lines[0].startswith("✗ Provider"), lines
        yield wizard, step


@pytest.mark.asyncio
@pytest.mark.parametrize("track", TRACKS)
async def test_short_tier_summary_shows_eight_lines_and_all_exits(track, optional_extras):
    """AC#1: eight read-back lines and all five exits -- at 80x24, with the
    optional extras installed or not (``optional_extras``)."""
    async with _summary_with_every_exit(track, (80, 24)) as (wizard, step):
        visible = _summary_visible_lines(wizard, step)
        extras = "extras present" if optional_extras else "extras missing"
        assert len(visible) >= 8, (
            f"{track}, {extras}: only {len(visible)} read-back lines visible "
            f"at 80x24: {visible}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("track", TRACKS)
async def test_100x30_summary_shows_eight_read_back_rows_and_all_exits(
    track, optional_extras
):
    """Review r2 (R2-4/F3, coordinator ruling C): the fit list at 100x30.

    The regular tier kept the spaced exits there, so the Summary painted 2
    (Quick) or 5 (Full) read-back rows -- against 14 at 100x29, in the short
    tier. From 30 up to 40 rows the Summary is compact now: every row between
    its title or defaults note and the exits is read-back (the shared helper
    checks it). Counted in painted rows, as the r2 live review measured:
    Quick's Tools line wraps onto five rows at this width, so Quick shows six
    whole lines (eight need 18 step rows; the regular frame leaves 15 --
    Implementation Notes). Full shows eight whole lines with the optional
    extras installed or not (``optional_extras``, CI extras round).
    """
    async with _summary_with_every_exit(track, (100, 30)) as (wizard, step):
        extras = "extras present" if optional_extras else "extras missing"
        painted = _summary_visible_rows(wizard, step)
        assert len(painted) >= 8 and all(painted), (
            f"{track}, {extras}: {len(painted)} read-back rows at 100x30, "
            f"blank ones included: {painted}"
        )
        if track == wizard_state.TRACK_FULL:
            lines = _summary_visible_lines(wizard, step)
            assert len(lines) >= 8, (
                f"{extras}: only {len(lines)} lines at 100x30: {lines}"
            )


@pytest.mark.asyncio
async def test_switching_from_quick_to_full_clears_the_quick_defaults_note():
    """CI extras review (Minor 4): the Summary step is not rebuilt when the
    track changes, and only Quick wrote its defaults note. Quick's Summary,
    back to Welcome, Full, then the Summary again kept "Left at recommended
    defaults: ..." at three rows, contradicting "never on Full"."""
    async with _opened(wizard_state.TRACK_QUICK, (80, 24)) as (pilot, wizard):
        await _show(pilot, wizard, wizard_state.STEP_SUMMARY)
        _container, step = current_step(wizard)
        note = step.query_one("#setup-summary-defaults-note", Static)
        await wait_until(pilot, lambda: bool(str(note.render()).strip()))
        assert "Left at recommended defaults" in str(note.render())  # precondition
        await _show(pilot, wizard, wizard_state.STEP_WELCOME)
        _container, welcome = current_step(wizard)
        full = welcome.query_one("#setup-track-full")
        full.value = True
        await _settle(pilot)
        wizard.query_one("#wizard-next", Button).press()
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _show(pilot, wizard, wizard_state.STEP_SUMMARY)
        _container, step = current_step(wizard)
        assert step.query_one("#setup-summary-defaults-note", Static) is note
        await wait_until(
            pilot,
            lambda: step._render_worker is not None and step._render_worker.is_finished,
        )
        await _settle(pilot)
        assert str(note.render()).strip() == "", (
            f"the Quick note survived the switch to Full: {str(note.render())!r}"
        )
        assert note.has_class("setup-frame-summary-note-empty")
        _assert_read_back_right_under_its_heading(step, "80x24 Quick -> Full")


@pytest.mark.asyncio
async def test_120x40_summary_exits_keep_their_spacing():
    """Ruling C: the compact Summary stops below 40 rows; 120x40 is unchanged.

    The exits stay two docked rows with a blank row under each, as on dev.
    """
    async with _opened(wizard_state.TRACK_QUICK, (120, 40)) as (pilot, wizard):
        await _show(pilot, wizard, wizard_state.STEP_SUMMARY)
        _container, step = current_step(wizard)
        first = step.query_one("#setup-exit-library", Button)
        second = step.query_one("#setup-exit-home", Button)
        actions = step.query_one(".setup-summary-actions")
        assert actions.styles.dock == "bottom"
        assert second.region.y - first.region.y == 2, (first.region, second.region)
        assert actions.region.bottom - second.region.bottom == 2, (
            actions.region,
            second.region,
        )


def test_attention_first_orders_x_then_bang_then_build_order():
    """AC#1 (review r1 B-F4/F5): the order itself, without the Pilot.

    No Summary line starts with '!' today (``SummaryRow.glyph`` is ✓, – or
    ✗); the rank is kept for the outcome record (TASK-34100.9), so it is
    pinned here with synthetic lines rather than left unexercised.
    """
    lines = [
        "✓ Provider — OpenAI",
        "– Voice — default",
        "! Model — not checked",
        "✗ Search — step couldn't be shown",
        "✓ Theme — textual-dark",
        "! Tools — 2 of 8 on",
        "✗ Provider — no credentials",
    ]
    assert attention_first(lines) == [
        "✗ Search — step couldn't be shown",
        "✗ Provider — no credentials",
        "! Model — not checked",
        "! Tools — 2 of 8 on",
        "✓ Provider — OpenAI",
        "– Voice — default",
        "✓ Theme — textual-dark",
    ]
    assert attention_first([]) == []
    assert attention_first(["", "✗ a"]) == ["✗ a", ""]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((80, 24), (120, 40)), ids=("80x24", "120x40"))
async def test_summary_lines_put_attention_first_at_every_size(size, monkeypatch):
    """AC#1: ✗ then ! then today's order; the order never depends on size.

    A step that failed to compose adds its ✗ line at the END of the build
    (TASK-1266), behind every – line; it must still be listed first.
    """
    monkeypatch.setattr(
        SetupWizardContainer, "compose_failed_steps", lambda self: ["Search"]
    )
    async with _opened(wizard_state.TRACK_FULL, size) as (pilot, wizard):
        await _show(pilot, wizard, wizard_state.STEP_SUMMARY)
        _container, step = current_step(wizard)
        rows = step.query_one("#setup-summary-rows", Static)
        await wait_until(pilot, lambda: bool(str(rows.render()).strip()))
        lines = [line for line in str(rows.render()).splitlines() if line.startswith(_GLYPHS)]
        assert any(line.startswith("✗ Search — step couldn't be shown") for line in lines)
        rank = {"✗": 0, "!": 1}
        ranks = [rank.get(line[:1], 2) for line in lines]
        assert ranks == sorted(ranks), lines


@pytest.mark.asyncio
async def test_short_tier_focused_nav_button_differs_without_colour(monkeypatch):
    """AC#1: a one-row button shows focus by shape, not colour, under NO_COLOR.

    Review r1 (F3/F1): the first version compared focused Cancel with Back,
    which is disabled on Welcome and paints no attributes at all, so it passed
    whatever focus looked like. Now the same enabled button is read unfocused
    and focused through the app's NO_COLOR line filters: it must gain a text
    attribute without moving, and differ from the enabled, unfocused Next.
    """
    monkeypatch.setenv("NO_COLOR", "1")
    async with _opened(wizard_state.TRACK_QUICK, (80, 24)) as (pilot, wizard):
        assert wizard.app.no_color
        next_button = wizard.query_one("#wizard-next", Button)
        cancel = wizard.query_one("#wizard-cancel", Button)
        assert not next_button.disabled and not cancel.disabled
        next_button.focus()
        await _settle(pilot)
        region = cancel.region
        assert region.height == next_button.region.height == 1
        unfocused = _text_attributes(wizard, cancel)
        cancel.focus()
        await _settle(pilot)
        assert wizard.app.focused is cancel
        assert cancel.region == region, "focus changed the button's size or place"
        focused = _text_attributes(wizard, cancel)
        assert focused - unfocused, (
            "focus adds no non-colour attribute to the one-row button "
            f"(focused {focused}, unfocused {unfocused})"
        )
        other = _text_attributes(wizard, next_button)
        assert focused - other, (
            f"focused Cancel {focused} looks like the unfocused Next {other}"
        )


@pytest.mark.asyncio
async def test_provider_key_field_stays_visible_with_a_pinned_error_at_80x24():
    """AC#1 + AC#14: the pinned ✗ line shrinks the viewport; the field stays."""
    async with _opened(
        wizard_state.TRACK_QUICK, (80, 24), wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        await pick_provider(pilot, step, "openai")
        field = key_input(step)
        field.focus()
        await _settle(pilot)
        assert _fully_visible(field)
        step.show_step_error(
            "OpenAI rejected this key (401). Check it and try again, or "
            "continue without checking."
        )
        await _settle(pilot)
        assert wizard.app.focused is field
        assert step.region.contains_region(field.region) and _fully_visible(field), (
            f"the key field at {field.region} left the viewport {step.region} "
            "once the error was pinned"
        )


@pytest.mark.asyncio
async def test_the_key_field_comes_back_when_the_pinned_error_clears():
    """AC#14 (review r1 B-F6): the other direction -- the error hides.

    With the step scrolled to its top the focused field sits below the fold;
    clearing the pinned error grows the viewport, and that size change must
    bring the field back. At 80x18 the field starts below where the grown
    viewport ends, so growing alone cannot uncover it (at 80x24 it can, which
    is why this runs one size down).
    """
    async with _opened(
        wizard_state.TRACK_QUICK, (80, 18), wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        await pick_provider(pilot, step, "openai")
        field = key_input(step)
        field.focus()
        await _settle(pilot)
        step.show_step_error("OpenAI rejected this key (401). Check it and try again.")
        await _settle(pilot)
        assert _fully_visible(field), "the shrink direction re-reveals the field"
        strip = wizard.query_one("#setup-step-error-pinned", Static)
        freed = strip.outer_size.height
        assert freed > 0
        step.scroll_home(animate=False, immediate=True)
        await _settle(pilot)
        assert field.region.y >= step.region.bottom + freed, (
            f"precondition: the field at {field.region} must sit below where "
            f"the viewport {step.region} ends once it grows by {freed} rows"
        )
        step.clear_step_error()
        await _settle(pilot)
        assert wizard.app.focused is field
        assert step.region.contains_region(field.region) and _fully_visible(field), (
            f"the key field at {field.region} stayed out of {step.region} once "
            "the pinned error cleared"
        )


@pytest.mark.asyncio
async def test_choice_labels_keep_their_keyword_at_80x24():
    """AC#1: a cut-short choice label never hides its keyword.

    A standing guard rather than a RED test: Welcome, Provider and Voice
    already lead with the keyword on dev, and no label needed changing. Every
    radio choice and checkbox on the Full track (both are ``ToggleButton``)
    is scrolled into view, and so is every provider in Provider's list (an
    ``OptionList``, review r1 F3); each painted row must still contain the
    words before the label's first ' — ', ' · ' or ' ('.
    """
    async with _opened(wizard_state.TRACK_FULL, (80, 24)) as (pilot, wizard):
        checked = providers = 0
        for step_id in wizard_state.active_step_ids(
            wizard_state.TRACK_FULL, key_entered=False
        ):
            await _show(pilot, wizard, step_id)
            _container, step = current_step(wizard)
            for button in step.query("ToggleButton"):
                if not button.display or not button.region.width:
                    continue
                label = str(button.label).strip()
                button.scroll_visible(animate=False, immediate=True)
                await pilot.pause()
                region = button.content_region  # a checkbox has a tall border
                row = _row_text(wizard, region.y)[region.x : region.right]
                assert _keyword(label) in row, (
                    f"{step_id}: {label!r} is painted as {row.strip()!r}"
                )
                checked += 1
            for choices in step.query(OptionList):
                if not choices.display or not choices.region.width:
                    continue
                choices.focus()
                await pilot.pause()
                for index, option in enumerate(choices.options):
                    if option.disabled:
                        continue
                    label = str(option.prompt).strip()
                    choices.highlighted = index
                    await pilot.pause()
                    region = _highlighted_row(choices)
                    assert region is not None
                    row = _row_text(wizard, region.y)[region.x : region.right]
                    assert _keyword(label) in row, (
                        f"{step_id}: {label!r} is painted as {row.strip()!r}"
                    )
                    providers += 1
        assert checked >= 10, f"only {checked} choices were checked"
        assert providers >= 20, f"only {providers} list options were checked"


# -- AC#2: first paint and focus scrolling ---------------------------------


async def _refocus_from_the_nav(pilot, wizard, step, target: Widget) -> bool:
    """Focus Next, scroll the step home, then give ``target`` focus again.

    Returns whether ``target`` was wholly in view before it got focus back.
    """
    wizard.query_one("#wizard-next", Button).focus()
    await _settle(pilot)
    step.scroll_home(animate=False, immediate=True)
    await _settle(pilot)
    was_visible = _fully_visible(target)
    target.focus()
    await _settle(pilot)
    assert wizard.app.focused is target
    return was_visible


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size", ((80, 24), (100, 30), (80, 15)), ids=("80x24", "100x30", "80x15")
)
@pytest.mark.parametrize("track", TRACKS)
async def test_welcome_first_paint_shows_heading_and_focused_track_choice(track, size):
    """AC#2: Welcome shows its heading and the focused track choice together.

    Review r2 (R2-5): at 80x24 the choice is in view with or without the
    wizard's minimal-scroll ``set_focus`` (the step area's first resize
    re-reveals focus the same way), so this test could not tell the two
    apart. Focus coming back to the choice from the nav, with the step
    scrolled home, goes through ``set_focus`` alone; at 80x15, where the
    choice starts a row below the fold, Textual's own centring scrolls the
    heading away (scroll 3) where the smallest scroll keeps it (scroll 1).
    """
    async with _opened(track, size) as (pilot, wizard):
        _container, step = current_step(wizard)
        heading = step.query_one(".setup-title", Static)
        choice = step.query_one("#setup-track-choice")
        assert wizard.app.focused is choice
        assert _fully_visible(heading), f"heading at {heading.region} is scrolled away"
        assert _fully_visible(choice) and step.region.contains_region(choice.region)
        was_visible = await _refocus_from_the_nav(pilot, wizard, step, choice)
        if size == (80, 15):
            assert not was_visible, "precondition: the choice starts below the fold"
        assert _fully_visible(heading), (
            f"focus back on the choice scrolled the heading away ({step.scroll_y})"
        )
        assert _fully_visible(choice) and step.region.contains_region(choice.region)


def _content_rows(step: Widget, widget_rows: tuple[int, int]) -> tuple[int, int]:
    """Screen rows ``(top, bottom)`` as rows of ``step``'s scrolled content."""
    shift = int(step.scroll_y) - step.scrollable_content_region.y
    return widget_rows[0] + shift, widget_rows[1] + shift


def _focus_anchor(step: Widget, focused: Widget) -> tuple[int, int] | None:
    """The screen rows a step's first paint must show for ``focused``.

    The highlighted row for the provider list (its own reveal target), the
    widget otherwise; None for a control docked outside the scrolled content
    (the Summary's exits) or outside the step (the nav buttons).
    """
    if step not in focused.ancestors:
        return None
    node: Widget | None = focused
    while node is not None and node is not step:
        if node.styles.dock not in ("", "none"):
            return None
        node = node.parent if isinstance(node.parent, Widget) else None
    if isinstance(focused, ProviderChoiceList) and focused.highlighted is not None:
        row = _highlighted_row(focused)
        return None if row is None else (row.y, row.bottom)
    return focused.region.y, focused.region.bottom


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((80, 24), (100, 30)), ids=("80x24", "100x30"))
async def test_each_step_opens_with_its_heading_when_its_focus_fits_under_it(
    size, optional_extras
):
    """A step's first paint keeps its heading whenever the focused control
    fits under it, with the optional extras installed or not (CI extras
    round, follow-up 1).

    Without the search extras the Search step shows its keyword-mode note
    under the choice, and the reveal of that helper line (review r2
    g09v6-r2-F5) scrolled the step one row at 100x30: the heading "Search
    your documents (optional)" went above the fold on first paint, though
    the choice fitted under it. The note still starts in view, and shows
    whole wherever it fits under the heading too.
    """
    extras = "extras present" if optional_extras else "extras missing"
    async with _opened(wizard_state.TRACK_FULL, size) as (pilot, wizard):
        checked = []
        for step_id in wizard_state.active_step_ids(
            wizard_state.TRACK_FULL, key_entered=False
        ):
            await _show(pilot, wizard, step_id)
            _container, step = current_step(wizard)
            where = f"{size[0]}x{size[1]} {extras} {step_id}"
            heading = next(
                (title for title in step.query(".setup-title") if title.display),
                None,
            )
            focused = wizard.app.focused
            anchor = None if focused is None else _focus_anchor(step, focused)
            if heading is None or anchor is None:
                continue
            view = step.scrollable_content_region.height
            heading_top = _content_rows(step, (heading.region.y, heading.region.bottom))[0]
            anchor_bottom = _content_rows(step, anchor)[1]
            if anchor_bottom - heading_top > view:
                continue  # the control cannot show with the heading
            checked.append(step_id)
            assert _fully_visible(heading), (
                f"{where}: the heading at {heading.region} is scrolled away "
                f"(scroll {step.scroll_y}) though {focused!r} fits under it"
            )
            _assert_focus_visible(wizard, where)
            if step_id == wizard_state.STEP_RAG and not optional_extras:
                note = step.query_one("#setup-rag-keyword-mode", Static)
                viewport = step.scrollable_content_region
                assert viewport.y <= note.region.y < viewport.bottom, (
                    f"{where}: the keyword-mode note at {note.region} does not "
                    f"start in the viewport {viewport}"
                )
                note_bottom = _content_rows(step, (note.region.y, note.region.bottom))[1]
                if note_bottom - heading_top <= view:
                    assert _fully_visible(note), (
                        f"{where}: the keyword-mode note at {note.region} fits "
                        f"under the heading but is cut"
                    )
        assert wizard_state.STEP_RAG in checked, (
            f"{size} {extras}: the Search step was never checked: {checked}"
        )


@pytest.mark.asyncio
async def test_tabbing_back_up_to_the_search_choice_shows_its_heading_and_label(
    optional_extras,
):
    """CI extras review (Minor 3): Shift+Tab back up keeps what fits above.

    At 100x30 without the search extras, Tab from the Search choice scrolled
    the step down to the next control, and Shift+Tab back landed on the
    choice at scroll 6: the choice was in view, so nothing scrolled, and the
    heading and the "When you chat:" question above it stayed off screen,
    though all three fit at scroll 0. The question is part of the choice's
    group now, and a reveal that scrolls up goes on to the heading when the
    control fits under it.
    """
    from tldw_chatbook.UI.Wizards.first_run_rag_state import SEARCH_CHOICE_LABEL

    extras = "extras present" if optional_extras else "extras missing"
    async with _opened(wizard_state.TRACK_FULL, (100, 30)) as (pilot, wizard):
        await _show(pilot, wizard, wizard_state.STEP_RAG)
        _container, step = current_step(wizard)
        choice = step.query_one("#setup-rag-auto-retrieve")
        heading = step.query_one(".setup-title", Static)
        label = step.query(".setup-field-label").first()
        assert str(label.render()).strip() == SEARCH_CHOICE_LABEL
        assert wizard.app.focused is choice
        await pilot.press("tab")
        await _settle(pilot)
        if not optional_extras:
            assert step.scroll_y > 0, "precondition: Tab scrolls the step down"
        await pilot.press("shift+tab")
        await _settle(pilot)
        assert wizard.app.focused is choice
        for name, widget in (("heading", heading), ("question", label), ("choice", choice)):
            assert _fully_visible(widget), (
                f"{extras}: the {name} at {widget.region} is off screen after "
                f"Tab and Shift+Tab (scroll {step.scroll_y})"
            )
        if optional_extras:
            return  # the whole step fits: nothing below scrolls
        # Focus coming back while the choice and its note are in view but
        # the question just above is not: the question is the choice's.
        wizard.query_one("#wizard-back", Button).focus()
        await _settle(pilot)
        view = step.scrollable_content_region
        step.scroll_to(
            y=choice.region.y - view.y + int(step.scroll_y), animate=False, immediate=True
        )
        await _settle(pilot)
        note = step.query_one("#setup-rag-keyword-mode", Static)
        assert _fully_visible(choice) and _fully_visible(note), "precondition"
        assert not _fully_visible(label), "precondition: the question is above"
        choice.focus()
        await _settle(pilot)
        for name, widget in (("heading", heading), ("question", label), ("choice", choice)):
            assert _fully_visible(widget), (
                f"{extras}: the {name} at {widget.region} is off screen when "
                f"focus returns to the choice (scroll {step.scroll_y})"
            )


@pytest.mark.asyncio
async def test_moving_focus_scrolls_the_least_that_shows_the_target():
    """AC#2: never centre -- a control just below the fold lands on the bottom edge."""
    async with _opened(
        wizard_state.TRACK_FULL, (100, 30), wizard_state.STEP_TOOLS
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        step.scroll_home(animate=False, immediate=True)
        await _settle(pilot)
        viewport = step.scrollable_content_region
        below = [
            widget
            for widget in step.query("Switch")
            if widget.region.y >= viewport.bottom
        ]
        assert below, "the Tools step needs a switch below the fold at 100x30"
        target = below[0]
        before = step.scroll_y
        needed = target.region.bottom - viewport.bottom
        target.focus()
        await _settle(pilot)
        assert _fully_visible(target)
        # The smallest scroll brings the target's last row onto the viewport's
        # last row; Textual's own minimal reveal keeps the widget's gutter as
        # spacing (``scroll_to_widget``), so allow that much -- centring
        # scrolled 9 rows here on dev.
        scrolled = step.scroll_y - before
        assert needed <= scrolled <= needed + target.gutter.bottom, (
            f"scrolled {scrolled} rows to show a target {needed} rows below the "
            f"fold; it sits at {target.region}, viewport "
            f"{step.scrollable_content_region}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("track", TRACKS)
async def test_provider_opens_with_its_heading_and_highlighted_provider_at_100x30(
    track,
):
    """AC#2 (review r1 g09v-1): a focused list's target is its highlighted row.

    Revealing the whole 12-row provider list opened Provider at 100x30
    scrolled past its heading and intro (dev showed them, with the list's
    bottom rows below the fold). Moving the highlight scrolls the step on
    its own, so the highlighted row is what has to show -- and still does
    after the highlight walks past the fold.
    """
    async with _opened(track, (100, 30), wizard_state.STEP_PROVIDER) as (
        pilot,
        wizard,
    ):
        _container, step = current_step(wizard)
        choices = step.query_one("#setup-provider-choice", OptionList)
        assert wizard.app.focused is choices
        for selector in (".setup-title", ".setup-subtitle"):
            text = step.query_one(selector, Static)
            assert _fully_visible(text), (
                f"{selector} at {text.region} is scrolled out of {step.region}"
            )
        _assert_focus_visible(wizard, f"100x30 {track} Provider first paint")
        for _ in range(12):
            await pilot.press("down")
        await _settle(pilot)
        _assert_focus_visible(wizard, f"100x30 {track} Provider after 12 x Down")


@pytest.mark.asyncio
async def test_tabbing_to_a_field_reveals_its_helper_lines_too():
    """AC#2 (review r2 g09v6-r2-F5): the reveal shows the control's group.

    At 120x40, Tab from the provider list to the key field scrolled just far
    enough to put the field on the step's last row, so the help under it
    ('Needs an OpenAI API key -- paste it above ...') stayed below the fold;
    dev's centring had shown it. The smallest scroll now shows the field
    and the helper and status lines under it, never centring.
    """
    async with _opened(
        wizard_state.TRACK_QUICK, (120, 40), wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        await pick_provider(pilot, step, "openai")
        await _settle(pilot)
        choices = step.query_one("#setup-provider-choice", OptionList)
        choices.focus()
        step.scroll_home(animate=False, immediate=True)
        await _settle(pilot)
        field = key_input(step)
        helper = step.query_one("#setup-provider-key-status", Static)
        assert "Needs an OpenAI API key" in str(helper.render())
        assert not _fully_visible(helper), "precondition: the help is below the fold"
        before = step.scroll_y
        for _ in range(4):  # the Authentication title may take focus first
            await pilot.press("tab")
            await _settle(pilot)
            if wizard.app.focused is field:
                break
        assert wizard.app.focused is field
        assert _fully_visible(field) and step.region.contains_region(field.region)
        assert _fully_visible(helper) and step.region.contains_region(helper.region), (
            f"the key field's help at {helper.region} is outside the step "
            f"{step.region} after Tab"
        )
        # The least that shows the help: its last row on the step's last row.
        assert helper.region.bottom == step.scrollable_content_region.bottom, (
            f"scrolled {step.scroll_y - before} rows; help at {helper.region}, "
            f"viewport {step.scrollable_content_region}"
        )


@pytest.mark.asyncio
async def test_arrowing_onto_a_provider_reveals_its_section():
    """AC#2 (review r2 g09v6-r2-F4): an arrow pick shows the provider's section.

    At 120x40, Down then Up onto OpenAI picked it and showed its
    Authentication box without scrolling the step, so the key field stayed
    below the fold; only Enter's pick scrolled to it. The section appearing
    is now revealed with the same smallest scroll, as far as it can go while
    the list being browsed stays in view: its top edge and the highlighted
    row (TASK-34100.6's rule for browsing).
    """
    async with _opened(
        wizard_state.TRACK_QUICK, (120, 40), wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        choices = step.query_one("#setup-provider-choice", OptionList)
        assert wizard.app.focused is choices
        for key in ("down", "up"):
            await pilot.press(key)
            await _settle(pilot)
        assert step.selected_provider_key == "openai"
        assert wizard.app.focused is choices, "browsing keeps focus on the list"
        field = key_input(step)
        assert _fully_visible(field) and step.region.contains_region(field.region), (
            f"the key field at {field.region} is below the fold of {step.region} "
            "after an arrow pick"
        )
        _assert_focus_visible(wizard, "120x40 Provider after Down, Up")
        assert choices.region.y >= step.region.y, (
            f"the list being browsed at {choices.region} left {step.region}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((80, 24), (80, 14)), ids=("80x24", "80x14"))
async def test_model_custom_input_is_on_screen_after_show_step(size):
    """AC#2: on Model with no provider, the focused custom-model field shows.

    Review r2 (R2-5): as on Welcome, the field is in view at 80x24 with or
    without the minimal-scroll ``set_focus``, so focus also comes back to it
    from the nav with the step scrolled home. At 80x14 the field then starts
    below the fold, and the smallest scroll lands its group on the step's
    last row; Textual's centring scrolled 4 rows where 1 shows it.
    """
    async with _opened(wizard_state.TRACK_QUICK, size) as (pilot, wizard):
        await _show(pilot, wizard, wizard_state.STEP_MODEL)
        focused = wizard.app.focused
        assert isinstance(focused, Input) and focused.id == "setup-model-custom"
        where = f"{size[0]}x{size[1]} Model"
        _assert_focus_visible(wizard, where)
        _container, step = current_step(wizard)
        was_visible = await _refocus_from_the_nav(pilot, wizard, step, focused)
        _assert_focus_visible(wizard, f"{where}, focus back from the nav")
        if size == (80, 14):
            assert not was_visible, "precondition: the field starts below the fold"
        if not was_visible:
            bottom = max(member.region.bottom for member in control_group(focused))
            assert bottom == step.scrollable_content_region.bottom, (
                f"{where}: scrolled {step.scroll_y} rows; the field's group ends "
                f"on row {bottom}, the step on {step.scrollable_content_region.bottom}"
            )


@pytest.mark.asyncio
async def test_a_step_change_reveals_focus_once_the_new_step_has_layout():
    """Code review item 2: AC#2's reveal waits for the step it reveals in.

    ``show_step`` focuses a control in a step that was ``display: none``, and
    the reveal ran after the next refresh -- before that step had any layout
    (every region still ``Region(0, 0, 0, 0)``), so it moved nothing and
    nothing revealed afterwards. Welcome -> Provider -> Model at 80x14 left
    the custom-model field at rows 10-13 while the step ended on row 12.
    """
    async with _opened(wizard_state.TRACK_QUICK, (80, 14)) as (pilot, wizard):
        for step_id in (wizard_state.STEP_PROVIDER, wizard_state.STEP_MODEL):
            await _show(pilot, wizard, step_id)
        focused = wizard.app.focused
        assert isinstance(focused, Input) and focused.id == "setup-model-custom"
        _assert_focus_visible(wizard, "80x14 Welcome -> Provider -> Model")


@pytest.mark.asyncio
async def test_back_to_provider_shows_the_picked_providers_row():
    """Code review item 2: the same on the way back.

    Back from Model to Provider with OpenAI picked, at 100x30, left the
    focused list's highlighted OpenAI row on row 6, above the step's first
    row (9): the step kept the scroll it had when it was hidden.
    """
    async with _opened(
        wizard_state.TRACK_QUICK, (100, 30), wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        await pick_provider(pilot, step, "openai")
        await _settle(pilot)
        await _show(pilot, wizard, wizard_state.STEP_MODEL)
        await _show(pilot, wizard, wizard_state.STEP_PROVIDER)
        assert isinstance(wizard.app.focused, ProviderChoiceList)
        _assert_focus_visible(wizard, "100x30 Back to Provider with OpenAI picked")


@pytest.mark.asyncio
async def test_the_step_change_reveal_outlasts_a_slow_tracker_recompose(monkeypatch):
    """Re-review item 2: the reveal waits for the layout, however long.

    The step-change reveal polled 25 times, 20 ms apart, for the new step's
    layout. A tracker recompose that held ``App.batch_update`` for 0.7 s
    outlasted that, and the poll gave up silently with the Model custom
    field outside the step -- the original bug. The reveal now waits on the
    screen's ``screen_layout_refresh_signal``, which Textual publishes at
    the end of every layout refresh.
    """
    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import SetupWizardProgress

    original = SetupWizardProgress.recompose

    async def slow_recompose(self):
        async with self.batch():
            await asyncio.sleep(0.7)
        await original(self)

    monkeypatch.setattr(SetupWizardProgress, "recompose", slow_recompose)
    async with _opened(wizard_state.TRACK_QUICK, (80, 14)) as (pilot, wizard):
        container = wizard.query_one(SetupWizardContainer)
        for step_id in (wizard_state.STEP_PROVIDER, wizard_state.STEP_MODEL):
            container.show_step(container._step_index_for_id(step_id))
            await wait_for_step(pilot, wizard, step_id)
            for _ in range(60):  # 1.2 s: well past the held batch
                await pilot.pause(0.02)
        focused = wizard.app.focused
        assert isinstance(focused, Input) and focused.id == "setup-model-custom"
        _assert_focus_visible(wizard, "80x14 Model after a 0.7 s tracker batch")


@pytest.mark.asyncio
async def test_focus_away_and_back_before_the_layout_reveals_once(monkeypatch):
    """Re-review 2, item 3 (M3): one reveal per control, the latest one.

    Textual's ``Signal.subscribe`` appends, so when focus left the Model
    custom field and came back while its reveal was still waiting for the
    new step's layout, both waiting reveals fired in one frame; the second
    read regions the first one's scroll had made stale and scrolled one row
    too far (80x14 Model ended at 2 instead of 1). Focus moves away and back
    at the exact moment the first reveal starts waiting; only the latest
    reveal may act.
    """
    from tldw_chatbook.UI.Wizards import first_run_frame_tier as tier

    original = tier._after_next_layout
    moved: list[str] = []

    def away_and_back(screen, widget, callback):
        original(screen, widget, callback)
        if widget.id == "setup-model-custom" and not moved:
            moved.append(widget.id)
            screen.query_one("#wizard-cancel", Button).focus()
            widget.focus()

    monkeypatch.setattr(tier, "_after_next_layout", away_and_back)
    async with _opened(wizard_state.TRACK_QUICK, (80, 14)) as (pilot, wizard):
        await _show(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _show(pilot, wizard, wizard_state.STEP_MODEL)
        await _settle(pilot, rounds=20)
        assert moved, "precondition: the custom field's reveal waited for the layout"
        _container, step = current_step(wizard)
        custom = wizard.query_one("#setup-model-custom", Input)
        assert wizard.app.focused is custom
        _assert_focus_visible(wizard, "80x14 Model after focus away and back")
        bottom = max(member.region.bottom for member in control_group(custom))
        assert bottom == step.scrollable_content_region.bottom, (
            f"scrolled to {step.scroll_y}: the field's group ends on row {bottom}, "
            f"the step on {step.scrollable_content_region.bottom}"
        )


# -- AC#3: one bottom row --------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((80, 24), (120, 28)), ids=("80x24", "120x28"))
@pytest.mark.parametrize(
    "step_id", (wizard_state.STEP_WELCOME, wizard_state.STEP_SUMMARY)
)
async def test_hints_and_small_terminal_note_share_the_last_row(size, step_id):
    """AC#3: hints whole; the note is cut short first, with an ellipsis."""
    async with _opened(wizard_state.TRACK_QUICK, size) as (pilot, wizard):
        await _show(pilot, wizard, step_id)
        _container, step = current_step(wizard)
        _assert_hints_whole(wizard, step, f"{size} {step_id}")
        hints = wizard.query_one("#setup-key-hints", Static)
        note = wizard.query_one("#setup-size-hint", Static)
        last = size[1] - 1
        assert hints.region.y == last == note.region.y, (
            f"hints at {hints.region}, note at {note.region}; the last row is {last}"
        )
        assert note.region.height == 1, "the note wraps instead of truncating"
        row = _row_text(wizard, last)
        assert f"Small terminal ({size[0]}×{size[1]})" in row, row
        full_note = str(note.render())
        if len(full_note) > note.region.width:
            assert row.rstrip().endswith("…"), row


# -- AC#10: tall terminals -------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("size", ((200, 60), (260, 70)), ids=("200x60", "260x70"))
async def test_tall_tier_panel_hugs_every_step_from_a_pinned_top(track, size):
    """AC#10 (review r2 R2-3/F2, coordinator ruling B): Next near the content.

    The panel sizes to its step, up to the 50-row cap, from a top pinned
    where a full panel would sit centred above the hints row (code review
    item 1), so the nav sits right under the content on every step of both
    tracks (Next moving between steps is accepted). The
    widest gap is reported; a fixed 50-row panel left Protect keys 30-31
    blank rows and Welcome 23-24 at 260x70. Provider's panel may pass the
    cap, by dev's list height only (ruling A, the next test). Provider's gap
    with nothing picked is 2: the second row is the horizontal-scrollbar row
    Textual adds to its stable-gutter auto height. It stays, because it also
    covers the wrap Textual's auto height does not count inside the gutter
    (re-review 3, item 3).
    """
    async with _opened(track, size) as (pilot, wizard):
        container = wizard.query_one(SetupWizardContainer)
        hints = wizard.query_one("#setup-key-hints", Static)
        nav = container.query_one(".wizard-navigation")
        gaps: dict[str, int] = {}
        for step_id in wizard_state.active_step_ids(track, key_entered=False):
            await _show(pilot, wizard, step_id)
            _container, step = current_step(wizard)
            region = container.region
            where = f"{size[0]}x{size[1]} {track} {step_id}"
            if step_id == wizard_state.STEP_PROVIDER and region.height > 50:
                # Ruling A: past the cap only for dev's provider-list height.
                choices = step.query_one("#setup-provider-choice", OptionList)
                assert choices.region.height == _dev_list_rows(size[1]), (
                    f"{where}: a {region.height}-row panel for a "
                    f"{choices.region.height}-row provider list"
                )
            else:
                assert region.height <= 50, f"{where}: the panel is {region.height} rows"
            # Code review item 1: the top is pinned per step from the height
            # alone -- where a full 50-row panel would sit centred above the
            # hints row (the last row), or Provider's own top, which leaves
            # room for its tallest section (re-review item 3; re-review 2,
            # item 2: the first row at these sizes).
            assert hints.region.y == size[1] - 1, where
            expected_top = (
                0
                if step_id == wizard_state.STEP_PROVIDER
                else (hints.region.y - 50) // 2
            )
            assert region.y == expected_top, (
                f"{where}: the panel's top is row {region.y}, not {expected_top}"
            )
            assert nav.region.bottom <= region.bottom, where
            gaps[step_id] = nav.region.y - _last_content_row(wizard, step) - 1
        widest = max(gaps, key=gaps.__getitem__)
        assert gaps[widest] <= CONTENT_NAV_GAP_MAX, (
            f"{size[0]}x{size[1]} {track}: {gaps[widest]} blank rows between "
            f"{widest}'s content and the nav bar (every step: {gaps})"
        )


@pytest.mark.asyncio
async def test_tall_tier_capped_step_keeps_the_nav_when_an_error_line_pins():
    """Ruling B: the cap holds while the frame around the step grows.

    Tools is taller than the 50-row panel at 260x70 and scrolls inside it. A
    pinned error adds two rows of frame, so the step's row budget must
    shrink by two, or the panel overflows its cap and the nav is cut off;
    and with the error gone, a step taller than the cap gets all 50 rows.
    """
    async with _opened(
        wizard_state.TRACK_FULL, (260, 70), wizard_state.STEP_TOOLS
    ) as (pilot, wizard):
        container = wizard.query_one(SetupWizardContainer)
        _container, step = current_step(wizard)
        assert step.max_scroll_y > 0, "precondition: Tools scrolls at 260x70"
        step.show_step_error("Couldn't save the tool settings. Try again.")
        await _settle(pilot)
        strip = wizard.query_one("#setup-step-error-pinned", Static)
        assert strip.display and strip.region.height
        assert container.region.height <= 50, container.region
        for button_id in ("#wizard-back", "#wizard-next"):
            button = wizard.query_one(button_id, Button)
            assert _fully_visible(button) and container.region.contains_region(
                button.region
            ), f"{button_id} at {button.region} left the panel {container.region}"
        step.clear_step_error()
        await _settle(pilot)
        assert container.region.height == 50, (
            f"Tools scrolls inside a {container.region.height}-row panel"
        )


def _option_row_y(choices: OptionList, option_id: str) -> int:
    """The screen row ``choices`` paints option ``option_id`` on, as laid out now."""
    index = choices.get_option_index(option_id)
    choices._update_lines()
    return choices.content_region.y + choices._index_to_line[index] - int(choices.scroll_y)


#: The first fourteen rows of the provider list: the Popular four, then the
#: Cloud group's first ten -- keyed providers with an Authentication box,
#: and Azure, Qianfan and BytePlus with fields of their own.
DOUBLE_CLICK_PROVIDERS = (
    "openai",
    "anthropic",
    "ollama",
    "llama_cpp",
    "arcee",
    "azure",
    "qianfan",
    "baseten",
    "byteplus",
    "cerebras",
    "cloudflare",
    "cohere",
    "commandcode",
    "databricks",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", DOUBLE_CLICK_PROVIDERS)
@pytest.mark.parametrize("size", ((200, 60), (260, 70)), ids=("200x60", "260x70"))
async def test_tall_tier_double_click_picks_the_provider_clicked(size, provider):
    """Code review item 1 and re-review item 1: nothing moves under the pointer.

    Ruling B as first built left an auto-height panel in a centred screen,
    so a pick that grew the step re-centred the whole panel between the two
    clicks of a double-click: at 200x60 a double-click on llama.cpp picked
    Baidu Qianfan and one on Ollama picked Azure OpenAI (dev stayed put).
    The pinned top fixed that, but a keyed provider still misfired: its key
    field's reveal scrolled the step while Provider still had the 50-row
    cap's step budget, and the scroll stayed after the panel grew (9 of 14
    at 200x60, BytePlus at 260x70). Provider now has its full ceiling from
    the start. The clicks are 0.15 s apart, as a person's are. At 50-54
    rows (50-56 at 100 columns) a keyed provider's double-click misfires on
    dev too, and still does here (8 or 9 of these 14 at 200 columns, 7 to 9
    at 100): the picked section's key field starts below the fold there, so
    revealing it has to scroll the step. That is filed as TASK-34100.12.5;
    the band's edge is pinned by the two keyed double-click tests below.
    """
    async with _opened(
        wizard_state.TRACK_QUICK, size, wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        choices = step.query_one("#setup-provider-choice", OptionList)
        x = choices.content_region.x + 4
        y = _option_row_y(choices, f"provider-{provider}")
        list_y = choices.region.y
        await pilot.click(offset=(x, y))
        await pilot.pause(0.15)
        await pilot.click(offset=(x, y))
        await _settle(pilot, rounds=10)
        where = f"{size[0]}x{size[1]} double-click on {provider}"
        assert step.selected_provider_key == provider, (
            f"{where} picked {step.selected_provider_key!r}"
        )
        assert choices.region.y == list_y, (
            f"{where}: the list moved from row {list_y} to {choices.region.y}"
        )


async def _keyed_double_click_misfires(size: tuple[int, int], monkeypatch) -> list[str]:
    """Double-click each of the 14 rows on a fresh visit; the ones that misfire."""
    from tldw_chatbook.Chat import local_server_discovery

    async def no_servers(_config, **_kwargs):
        return ()

    # Nothing found, so no found-server row shifts the list (TASK-34100.12.7).
    monkeypatch.setattr(local_server_discovery, "discover_local_servers", no_servers)
    missed: list[str] = []
    for provider in DOUBLE_CLICK_PROVIDERS:
        async with _opened(
            wizard_state.TRACK_QUICK, size, wizard_state.STEP_PROVIDER
        ) as (pilot, wizard):
            _container, step = current_step(wizard)
            choices = step.query_one("#setup-provider-choice", OptionList)
            x = choices.content_region.x + 4
            y = _option_row_y(choices, f"provider-{provider}")
            await pilot.click(offset=(x, y))
            await pilot.pause(0.15)
            await pilot.click(offset=(x, y))
            await _settle(pilot, rounds=10)
            if step.selected_provider_key != provider:
                missed.append(f"{provider} -> {step.selected_provider_key!r}")
    return missed


@pytest.mark.asyncio
@pytest.mark.xfail(
    strict=True,
    reason=(
        "TASK-34100.12.5: below 55 rows (57 at 100 columns) a keyed provider's "
        "key field starts below the fold, so the pick's reveal scrolls the step "
        "and the list moves up under the second click"
    ),
)
@pytest.mark.parametrize("size", ((200, 54), (100, 56)), ids=("200x54", "100x56"))
async def test_keyed_double_clicks_at_the_band_edge_pick_the_provider_clicked(
    size, monkeypatch
):
    """TASK-34100.12.5: RED until that task lands; strict, so a fix announces itself.

    The tallest sizes that still misfire, re-measured 2026-12-11: 9 of the 14
    rows at 200x54 and at 100x56 (clicks 0.15 s apart, a fresh visit each).
    Remove the xfail mark when the task lands.
    """
    missed = await _keyed_double_click_misfires(size, monkeypatch)
    assert not missed, f"{size[0]}x{size[1]}: {len(missed)} of 14 misfired: {missed}"


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((200, 55), (100, 57)), ids=("200x55", "100x57"))
async def test_keyed_double_clicks_just_above_the_band_pick_the_provider_clicked(
    size, monkeypatch
):
    """TASK-34100.12.5's band ends here: one row taller, all 14 pick the row clicked.

    Pairs with the strict xfail above (200x54, 100x56), so the band's upper
    edge is pinned from both sides.
    """
    missed = await _keyed_double_click_misfires(size, monkeypatch)
    assert not missed, f"{size[0]}x{size[1]}: {len(missed)} of 14 misfired: {missed}"


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((160, 52), (200, 60)), ids=("160x52", "200x60"))
async def test_the_tall_provider_list_keeps_one_height_while_discovery_arrives(
    size, monkeypatch
):
    """Nothing moves within a step: the provider list keeps its height.

    The tall tier sized the list to the larger of dev's 40vh and the step's
    leftover rows, and the leftover changed with content that arrives on
    its own: the list opened at 31 rows at 160x52 (32 at 200x60) and shrank
    to dev's height when local discovery's "Looked on this computer ..."
    block appeared, moving every row below it -- and a highlight scrolled
    into view just before landed outside the list (the flaky legacy-reveal
    test after re-review 2's stable gutter changed the timing). Provider's
    pinned top already leaves room for the tallest section, so the list is
    dev's height from the first frame to the last.
    """
    import threading

    from tldw_chatbook.Chat import local_server_discovery

    gate = threading.Event()  # the scan runs on a worker's own event loop

    async def held_scan(_config, **_kwargs):
        await asyncio.to_thread(gate.wait, 10)
        return ()

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", held_scan)
    async with _opened(
        wizard_state.TRACK_QUICK, size, wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        choices = step.query_one("#setup-provider-choice", OptionList)
        before = choices.region.height
        gate.set()
        block = step.query_one("#setup-provider-no-server")
        await wait_until(pilot, lambda: bool(block.display and block.region.height))
        await _settle(pilot, rounds=10)
        assert (before, choices.region.height) == (_dev_list_rows(size[1]),) * 2, (
            f"{size[0]}x{size[1]}: the list was {before} rows, then "
            f"{choices.region.height} once discovery answered "
            f"(dev's height: {_dev_list_rows(size[1])})"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size",
    ((200, 66), (200, 67), (200, 68), (260, 70)),
    ids=("200x66", "200x67", "200x68", "260x70"),
)
async def test_a_short_section_after_a_tall_one_shows_whole(size):
    """Re-review 2, item 4 (M4): BytePlus after llama.cpp is not clipped.

    Picking llama.cpp (whose section overflowed) and then BytePlus kept the
    step's vertical scrollbar: BytePlus's key note wrapped to three lines in
    the narrower step and the Authentication box's bottom row was clipped,
    while rows below the panel sat empty. The tall tier's Provider step keeps
    its scrollbar gutter now, so the width does not change with overflow.

    Since re-review 4 (item 1) Provider's content keeps the tallest height it
    has had this visit, so llama.cpp's overflow -- and its scrollbar -- stay
    as blank rows under BytePlus's shorter section; that is the accepted
    cost of a list that never moves under a double-click. What re-review 2
    fixed still holds: BytePlus's whole Authentication box shows, unscrolled.
    """
    async with _opened(
        wizard_state.TRACK_QUICK, size, wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        for provider in ("llama_cpp", "byteplus"):
            await click_provider_row(pilot, step, f"provider-{provider}")
            await _settle(pilot, rounds=10)
        assert step.selected_provider_key == "byteplus"
        where = f"{size[0]}x{size[1]} BytePlus after llama.cpp"
        auth = step.query_one("#setup-provider-auth-toggle")
        shown = step.scrollable_content_region
        assert (int(step.scroll_y), auth.region.bottom <= shown.bottom) == (0, True), (
            f"{where}: the step is scrolled {int(step.scroll_y)} and the "
            f"Authentication box ends on row {auth.region.bottom}, the step's "
            f"visible rows on {shown.bottom}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((100, 100), (80, 100)), ids=("100x100", "80x100"))
async def test_a_local_servers_whole_section_fits_below_providers_top(size, monkeypatch):
    """Re-review 2, item 2 (M2): Provider's top leaves room for what renders.

    Provider's top reserved a fixed 42 rows besides dev's list, measured in
    this harness -- where no discovery probe runs, so llama.cpp's "! Nothing
    is answering at ..." status line never renders and its section measured
    2-3 rows short. Live at 80x100 the local-server step then scrolled 2-3
    rows while 17 rows above the panel sat empty. The probe's refusal is
    stubbed here, so that line renders, and the whole step must fit.
    """
    from types import SimpleNamespace

    from tldw_chatbook.Chat import local_server_discovery
    from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
        ModelDiscoveryError,
        ModelDiscoveryResult,
    )

    async def nothing_found(_config, **_kwargs):
        return ()

    async def refused(**kwargs):
        return ModelDiscoveryResult(
            provider=kwargs.get("provider", "llama_cpp"),
            provider_list_key=None,
            endpoint_fingerprint=None,
            status="error",
            error=ModelDiscoveryError(
                kind="request_failed",
                message="Model discovery request failed.",
                recovery_hint="",
                category="connection_refused",
            ),
        )

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", nothing_found)
    wizard = _wizard(wizard_state.TRACK_QUICK, wizard_state.STEP_PROVIDER)
    wizard.app_instance.llm_provider_catalog_scope_service = SimpleNamespace(
        discover_models=refused
    )
    app = WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot)
        container = wizard.query_one(SetupWizardContainer)
        _container, step = current_step(wizard)
        top = container.region.y
        await pick_provider(pilot, step, "llama_cpp")
        status = step.query_one("#setup-provider-probe-status", Static)
        await wait_until(pilot, lambda: "Nothing is answering" in str(status.render()))
        await _settle(pilot, rounds=10)
        assert container.region.y == top, "the pick moved the panel"
        assert step.max_scroll_y == 0, (
            f"{size[0]}x{size[1]}: llama.cpp's section with its status line "
            f"overflows the step by {step.max_scroll_y} rows (panel top {top})"
        )


@pytest.mark.asyncio
async def test_provider_top_leaves_room_for_the_tallest_section():
    """Re-review item 3: arriving at Provider does not jump to the top row.

    At 220x100 the panel went from row 24 on Welcome to row 0 on Provider,
    with about 19 empty rows below it. Provider's top now comes from the
    terminal's height alone: as low as it can sit while still leaving room
    for dev's list plus the tallest section (a local server's), so a pick
    never moves it and the whole step still fits. Since re-review 4 (item 1)
    that section is the tallest reachable one, both collapsibles open and
    Find's results shown (42 rows), so the top is row 0 up to about 120 rows
    and this runs at 220x130 (row 7; Welcome's is 39).
    """
    async with _opened(wizard_state.TRACK_QUICK, (220, 130)) as (pilot, wizard):
        container = wizard.query_one(SetupWizardContainer)
        welcome_top = container.region.y
        await _show(pilot, wizard, wizard_state.STEP_PROVIDER)
        _container, step = current_step(wizard)
        provider_top = container.region.y
        assert 0 < provider_top <= welcome_top, (
            f"Provider's panel starts on row {provider_top} (Welcome's on {welcome_top})"
        )
        for provider in ("llama_cpp", "openai", "azure"):
            await pick_provider(pilot, step, provider)
            await _settle(pilot, rounds=10)
            assert container.region.y == provider_top, (
                f"picking {provider} moved the panel from row {provider_top} "
                f"to {container.region.y}"
            )
            assert step.max_scroll_y == 0, (
                f"with {provider} picked the step scrolls by {step.max_scroll_y}"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((220, 240), (100, 240)), ids=("220x240", "100x240"))
async def test_provider_never_starts_below_the_other_steps_top(size):
    """Re-review 2, item 1 (M1): "on Provider it starts higher" holds everywhere.

    Provider's top leaves room for dev's list (40% of the terminal) and the
    tallest section, while the other steps sit where a 50-row panel would be
    centred; past about 200 rows the first grows faster than the second, and
    Provider started below every other step (row 98 against 94 at 220x240).
    It is capped at the other steps' top, which only adds room below it.
    """
    async with _opened(wizard_state.TRACK_QUICK, size) as (pilot, wizard):
        container = wizard.query_one(SetupWizardContainer)
        welcome_top = container.region.y
        await _show(pilot, wizard, wizard_state.STEP_PROVIDER)
        _container, step = current_step(wizard)
        top = container.region.y
        where = f"{size[0]}x{size[1]}"
        assert top <= welcome_top, (
            f"{where}: Provider's panel starts on row {top}, below Welcome's {welcome_top}"
        )
        for provider in ("llama_cpp", "azure"):
            await pick_provider(pilot, step, provider)
            await _settle(pilot, rounds=10)
            assert container.region.y == top, f"{where}: picking {provider} moved the panel"
            assert step.max_scroll_y == 0, f"{where}: {provider}'s step scrolls"


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((200, 60), (260, 70)), ids=("200x60", "260x70"))
async def test_tall_tier_model_list_stays_put_while_models_load(size):
    """Code review item 1: the panel no longer re-centres as content grows.

    Loading 30 models at 200x60 moved the panel's top from row 15 to row 5,
    so everything in the step jumped up under the pointer. Now the top and
    the step's heading stay and the step grows downward; Next still follows
    the content. The list itself moves down only by the rows the Model step
    adds above it as the models arrive (the provider line grows from one row
    to three and a selection hint appears), as on dev.
    """
    async with _opened(
        wizard_state.TRACK_QUICK, size, wizard_state.STEP_MODEL
    ) as (pilot, wizard):
        container = wizard.query_one(SetupWizardContainer)
        _container, step = current_step(wizard)
        heading = step.query_one(".setup-title", Static)
        choices = step.query_one("#setup-model-choice")
        top, heading_y = container.region.y, heading.region.y
        await step._render_models([f"example-model-{i:02d}" for i in range(30)])
        await _settle(pilot)
        assert len(choices.query("RadioButton")) == 30
        assert (container.region.y, heading.region.y) == (top, heading_y), (
            f"panel top {top} -> {container.region.y}, heading {heading_y} -> "
            f"{heading.region.y} while the models loaded"
        )
        nav = container.query_one(".wizard-navigation")
        assert nav.region.y - _last_content_row(wizard, step) - 1 <= CONTENT_NAV_GAP_MAX


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((200, 60), (260, 70)), ids=("200x60", "260x70"))
async def test_tall_tier_arrowing_down_the_list_never_moves_the_panel(size):
    """Code review item 1: under the keyboard the panel stays put.

    Down from Anthropic onto Ollama at 260x70 moved the highlighted row up
    from row 21 to 17, because the local section re-centred the panel. Each
    Down now moves the highlight down the step's content; the panel's top
    never moves (a reveal may still scroll the step, as arrow picks do).
    """
    async with _opened(
        wizard_state.TRACK_QUICK, size, wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        container = wizard.query_one(SetupWizardContainer)
        _container, step = current_step(wizard)
        choices = step.query_one("#setup-provider-choice", OptionList)
        assert wizard.app.focused is choices
        choices.highlighted = choices.get_option_index("provider-anthropic")
        await _settle(pilot)
        top = container.region.y
        rows = [_highlighted_row(choices).y + int(step.scroll_y)]
        screen_rows = [_highlighted_row(choices).y]
        for _ in range(4):  # Ollama, llama.cpp, then past the Cloud heading
            await pilot.press("down")
            await _settle(pilot)
            assert container.region.y == top, (
                f"{size}: the panel moved from row {top} to {container.region.y}"
            )
            rows.append(_highlighted_row(choices).y + int(step.scroll_y))
            screen_rows.append(_highlighted_row(choices).y)
        assert rows == sorted(set(rows)), f"{size}: highlight content rows {rows}"
        if step.max_scroll_y == 0:
            assert screen_rows == sorted(set(screen_rows)), (
                f"{size}: the highlighted row moved {screen_rows}"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", TALL_TIER_PROVIDERS)
@pytest.mark.parametrize(
    "size", ((200, 50), (200, 60), (260, 70)), ids=("200x50", "200x60", "260x70")
)
async def test_tall_tier_provider_list_is_never_shorter_than_dev(size, provider):
    """AC#10 (review r2 R2-1/R2-2/F1, coordinator ruling A).

    The list takes the step's leftover rows and is never shorter than dev's
    40vh (r1's 18-row cap was shorter at every tall size). Where the terminal
    has the rows for dev's list plus the picked provider's own section, the
    whole step fits: at 260x70 llama.cpp and Ollama overflowed by 9 and Azure
    by 6, 'Check again' below the fold while 20 terminal rows sat empty. A
    panel too short for both keeps dev's list and takes every row the
    terminal has, never leaving empty rows above or below it.
    """
    async with _opened(
        wizard_state.TRACK_QUICK, size, wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        await pick_provider(pilot, step, provider)
        await _settle(pilot, rounds=10)
        container = wizard.query_one(SetupWizardContainer)
        choices = step.query_one("#setup-provider-choice", OptionList)
        where = f"{size[0]}x{size[1]} {provider}"
        dev_rows = _dev_list_rows(size[1])
        assert choices.region.height >= dev_rows, (
            f"{where}: the provider list is {choices.region.height} rows, "
            f"shorter than dev's {dev_rows}"
        )
        available = size[1] - 1  # the hints row is the screen's last row
        frame = container.region.height - step.region.height
        gutter = step.region.height - step.scrollable_content_region.height
        other = step.virtual_size.height - choices.outer_size.height
        if frame + gutter + other + dev_rows > available:
            assert choices.region.height == dev_rows, where
            assert container.region.height == available, (
                f"{where}: the panel is {container.region.height} of the "
                f"{available} rows the terminal has, and the step scrolls"
            )
            return
        assert step.max_scroll_y == 0, (
            f"{where}: the Provider step overflows its {step.region.height}-row "
            f"viewport by {step.max_scroll_y} rows"
        )
        section = [
            child
            for child in choices.parent.children
            if child.display and child.region.y >= choices.region.bottom
        ]
        assert section, f"{where}: no section under the list"
        for widget in (step.query_one(".setup-title", Static), choices, *section):
            assert _fully_visible(widget) and step.region.contains_region(
                widget.region
            ), f"{where}: {widget!r} at {widget.region} is not wholly in {step.region}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size, rows",
    (((120, 40), 7), ((200, 50), TALL_MODEL_LIST_ROWS), ((260, 70), TALL_MODEL_LIST_ROWS)),
    ids=("120x40", "200x50", "260x70"),
)
async def test_tall_tier_model_list_grows_into_the_panel(size, rows):
    """AC#10 (review r1 B-F2): a rendered list with 30 models, not a computed
    style -- 7 rows at 120x40 (TASK-1495's cap), 18 in the tall tier, with
    the custom-model field and the rest of the step still in view."""
    async with _opened(
        wizard_state.TRACK_QUICK, size, wizard_state.STEP_MODEL
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        await step._render_models([f"example-model-{i:02d}" for i in range(30)])
        await _settle(pilot)
        choices = step.query_one("#setup-model-choice")
        assert len(choices.query("RadioButton")) == 30
        assert choices.region.height == rows, (
            f"the model list is {choices.region.height} rows at {size}"
        )
        custom = step.query_one("#setup-model-custom", Input)
        assert _fully_visible(custom) and step.region.contains_region(custom.region)
        assert step.max_scroll_y == 0, (
            f"the Model step overflows by {step.max_scroll_y} rows at {size}"
        )


@pytest.mark.asyncio
async def test_120x40_keeps_the_key_field_above_the_fold_and_summary_docked():
    """AC#10: nothing changes at 120x40 (TASK-1495's cap)."""
    async with _opened(
        wizard_state.TRACK_QUICK, (120, 40), wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        await pick_provider(pilot, step, "openai")
        await _settle(pilot)
        field = key_input(step)
        assert _fully_visible(field) and step.region.contains_region(field.region)
        await _show(pilot, wizard, wizard_state.STEP_SUMMARY)
        _container, summary = current_step(wizard)
        actions = summary.query_one(".setup-summary-actions")
        assert actions.styles.dock == "bottom"


# -- AC#14: resize ---------------------------------------------------------


@pytest.mark.asyncio
async def test_a_resize_brings_the_focused_key_field_back_into_view():
    async with _opened(
        wizard_state.TRACK_QUICK, (200, 50), wizard_state.STEP_PROVIDER
    ) as (pilot, wizard):
        _container, step = current_step(wizard)
        await pick_provider(pilot, step, "openai")
        field = key_input(step)
        field.focus()
        await _settle(pilot)
        assert _fully_visible(field)
        await pilot.resize_terminal(80, 24)
        await _settle(pilot, rounds=10)
        assert wizard.app.focused is field
        assert step.region.contains_region(field.region) and _fully_visible(field), (
            f"after 200x50 -> 80x24 the key field is at {field.region}, viewport "
            f"{step.region}, scroll_y {step.scroll_y}"
        )
        await pilot.press("x")
        await _settle(pilot)
        assert field.value.endswith("x")
        # 80x24 leaves room for the field without scrolling; one size down it
        # sits below the fold unless the step viewport re-reveals it.
        await pilot.resize_terminal(80, 18)
        await _settle(pilot, rounds=10)
        assert step.region.contains_region(field.region) and _fully_visible(field), (
            f"after 80x24 -> 80x18 the key field is at {field.region}, viewport "
            f"{step.region}, scroll_y {step.scroll_y}"
        )
