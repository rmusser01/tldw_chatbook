"""ASCII-glyph mode swaps the app's own markers, never user text (TASK-34675).

``appearance.ascii_glyphs`` exists for terminals that draw the Console's
marker glyphs badly, so it replaces the markers the APP draws (the staged
attachment paperclip, a row's status glyph, a row's expand chevron) with
ASCII. It used to run every character of the composed label through the
fallback table, so a file, branch, check, task or agent name that itself
contained one of those characters (``✓``, ``▸``, ``●`` ...) was rewritten
too: ``todo ✓ ▸ v2.md`` painted as ``todo [x] > v2.md``.

Each test drives the real producer (the composer's own indicator seam, the
real Environment / Tasks projections, the real fleet row builder) with a
name that holds characters the table maps, turns the mode on, and reads
what the compositor paints.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest
from textual.app import ComposeResult
from textual.widgets import Static

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.UI.pump_probe import until
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.console_environment_state import (
    ENV_ROW_BRANCH,
    ENV_ROW_CHANGES,
    ENV_ROW_CHECKS,
    ENV_ROW_LOCAL,
    TASKS_ENTRY_ROW_PREFIX,
    TASKS_ROW_HEAD,
    BacklogTaskEntry,
    EnvironmentSnapshot,
    EnvSourceAvailability,
    GitEnvState,
    PrCheck,
    PrEnvState,
    TasksEnvState,
    project_environment_section,
    project_tasks_section,
)
from tldw_chatbook.Chat.console_inspector_state import (
    ConsoleInspectorSectionState,
    InspectorSectionRow,
)
from tldw_chatbook.UI.Console_Modules.agent import _fleet_row_from_handle
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_inspector_section import (
    ConsoleInspectorSection,
    ConsoleInspectorSectionRow,
)
from tldw_chatbook.Widgets.glyph_fallback import set_ascii_glyph_mode

#: A staged file whose own name holds two characters the table maps.
_FILE_NAME = "todo ✓ ▸ v2.md"
_FILE_LABEL = f"{_FILE_NAME} · 2 KB"
_BRANCH = "ui/▸-chevrons"
_CHECK = "lint ✓ format"
_CHANGED_PATH = "docs/✓-list.md"
_TASK_TITLE = "Draft ● review"
_AGENT = "pricing ✓ check"
_NOW = datetime(2026, 9, 4, tzinfo=timezone.utc)


@pytest.fixture
def ascii_glyphs():
    set_ascii_glyph_mode(True)
    try:
        yield
    finally:
        set_ascii_glyph_mode(False)


def _painted_text(app, widget) -> str:
    """What the compositor paints inside ``widget``'s region, whitespace-collapsed."""
    region = widget.region
    assert region.width > 0 and region.height > 0, f"{widget!r} is not laid out"
    strips = app.screen._compositor.render_strips()[region.y : region.bottom]
    return " ".join(
        " ".join(strip.crop(region.x, region.right).text for strip in strips).split()
    )


# --- staged-attachment indicator -------------------------------------------


class _ConsoleHost(ConsoleHarness):
    """The full Console, with the production stylesheets."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    ("ascii_mode", "expected"),
    [
        (True, f"[+] {_FILE_LABEL}"),
        (False, f"📎 {_FILE_LABEL}"),
    ],
    ids=["ascii", "unicode"],
)
async def test_staged_attachment_indicator_keeps_the_file_names_own_characters(
    ascii_mode, expected
):
    """The paperclip is the app's marker and turns into ``[+]``; the file
    name next to it is the user's and paints exactly as named."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _ConsoleHost(app)
    try:
        async with host.run_test(size=(140, 42)) as pilot:
            console = host.screen_stack[-1]
            await _wait_for_selector(console, pilot, "#console-native-composer")
            # After mount: app compose applies `appearance.ascii_glyphs`.
            set_ascii_glyph_mode(ascii_mode)
            store = console._ensure_console_chat_store()
            attachment = _staged_text_file(_FILE_NAME)
            assert attachment.label == _FILE_LABEL
            assert store.add_pending_attachment(store.ensure_session().id, attachment)
            # The sync can defer to a coalesced replay; wait for the paint.
            console._sync_console_control_bar()
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            indicator = composer.query_one("#console-attachment-indicator", Static)
            assert await until(lambda: indicator.region.width > 0, 10.0)
            await pilot.pause()
            assert _painted_text(host, indicator) == expected
    finally:
        set_ascii_glyph_mode(False)


def _staged_text_file(name: str) -> PendingAttachment:
    return PendingAttachment(
        file_path=f"/tmp/{name}",
        display_name=name,
        file_type="text",
        insert_mode="inline",
        text_content="- [ ] ship it\n",
        original_size=2048,
    )


# --- Inspect rows ----------------------------------------------------------


def _environment_rows(branch: str = _BRANCH) -> tuple[InspectorSectionRow, ...]:
    snapshot = EnvironmentSnapshot(
        git=GitEnvState(
            availability=EnvSourceAvailability.OK,
            root="/w",
            branch=branch,
            adds=3,
            dels=1,
            files=(_changed_file(_CHANGED_PATH),),
            stale=True,  # -> "blocked": the rows carry a leading status glyph
        ),
        pr=PrEnvState(
            availability=EnvSourceAvailability.OK,
            number=7,
            title="Chevrons",
            state="OPEN",
            checks=(PrCheck(name=_CHECK, conclusion="failure"),),
        ),
    )
    expanded = frozenset({ENV_ROW_CHANGES, ENV_ROW_LOCAL, ENV_ROW_CHECKS})
    return project_environment_section(snapshot, expanded, now=_NOW).rows


def _changed_file(path: str):
    from tldw_chatbook.Workspaces.change_tracking import ChangedFile

    return ChangedFile(path=path, status="M", adds=3, dels=1)


def _tasks_rows() -> tuple[InspectorSectionRow, ...]:
    snapshot = EnvironmentSnapshot(
        tasks=TasksEnvState(
            availability=EnvSourceAvailability.OK,
            in_progress=1,
            entries=(BacklogTaskEntry("12", _TASK_TITLE, "In Progress"),),
        )
    )
    return project_tasks_section(snapshot, frozenset({TASKS_ROW_HEAD})).rows


def _fleet_row() -> InspectorSectionRow:
    coordinator = FleetCoordinator(max_live=4, clock=time.monotonic)
    handle = coordinator.reserve("find pricing", _AGENT)
    coordinator.attach_run(handle.handle_id, "run-1")
    (live,) = coordinator.snapshot()
    return _fleet_row_from_handle(live, now=time.monotonic())


class _SectionHost(ConsolidatedCSSApp):
    def __init__(self, rows: tuple[InspectorSectionRow, ...]) -> None:
        super().__init__()
        self._rows = rows

    def compose(self) -> ComposeResult:
        yield ConsoleInspectorSection(
            title="Inspect", section_id="probe", rows=self._rows, id="probe-section"
        )


def _primary_static(app, row_id: str) -> Static:
    (row,) = [w for w in app.query(ConsoleInspectorSectionRow) if w.row_id == row_id]
    return row.query_one(".console-inspector-section-row-primary", Static)


def _fleet_expected() -> str:
    row = _fleet_row()
    assert row.primary_text.startswith(f"● {_AGENT}"), row.primary_text
    return "[*] " + row.primary_text.removeprefix("● ")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rows_factory", "row_id", "expected"),
    [
        # User text: a branch name, a changed file's path, a failing check's
        # name, a backlog task's title, a sub-agent's name. Each keeps its
        # own characters; the status glyph and chevron the app composed
        # around them still turn into ASCII.
        (_environment_rows, ENV_ROW_BRANCH, f"[!] {_BRANCH} >"),
        (_environment_rows, "env-file-0", f"M {_CHANGED_PATH}"),
        (_environment_rows, "env-check-0", f"[X] {_CHECK}"),
        (_tasks_rows, f"{TASKS_ENTRY_ROW_PREFIX}0", f"[*] task-12 · {_TASK_TITLE}"),
        (lambda: (_fleet_row(),), None, None),
        # App copy: every marker resolves, as before.
        (_environment_rows, ENV_ROW_CHANGES, "[!] Changes v"),
        (_environment_rows, "env-local-current", "Local instance [x]"),
    ],
    ids=["branch", "file", "check", "task", "agent", "changes", "local"],
)
async def test_inspect_rows_paint_user_text_literally_in_ascii_mode(
    ascii_glyphs, rows_factory, row_id, expected
):
    rows = rows_factory()
    if row_id is None:  # the fleet row: its id is the handle's, its text has elapsed
        row_id, expected = rows[0].row_id, _fleet_expected()
    app = _SectionHost(rows)
    async with app.run_test(size=(70, 30)) as pilot:
        await pilot.pause()
        assert _painted_text(app, _primary_static(app, row_id)) == expected


@pytest.mark.asyncio
async def test_inspect_row_patched_in_place_paints_user_text_literally(ascii_glyphs):
    """Same rows, new branch name: ``sync_state`` patches the mounted row
    in place (the second render seam) rather than recomposing."""
    app = _SectionHost(_environment_rows(branch="main"))
    async with app.run_test(size=(70, 30)) as pilot:
        await pilot.pause()
        before = _primary_static(app, ENV_ROW_BRANCH)
        assert _painted_text(app, before) == "[!] main >"

        section = app.query_one("#probe-section", ConsoleInspectorSection)
        section.sync_state(
            ConsoleInspectorSectionState(rows=_environment_rows(), summary="")
        )
        await pilot.pause()

        after = _primary_static(app, ENV_ROW_BRANCH)
        assert after is before, "the row was recomposed, not patched in place"
        assert _painted_text(app, after) == f"[!] {_BRANCH} >"


def test_inspect_row_shape_measures_user_text_as_painted(ascii_glyphs):
    """The third seam: the one-line fit and the structural key measure the
    text the row paints. A user's own ``✓`` stays one cell, so a name that
    fits as Unicode still fits in ASCII mode (measuring it as ``[x]`` would
    push it onto two lines and change the recompose key)."""
    from tldw_chatbook.Chat.console_inspector_state import SINGLE_LINE_ROW_BUDGET

    secondary = "4m"
    # Exactly at the budget as painted; two cells over if ✓ became [x].
    name = "✓" + "x" * (SINGLE_LINE_ROW_BUDGET - len(secondary) - 2)
    row = InspectorSectionRow(row_id="r", primary_text=name, secondary_text=secondary)

    widget = ConsoleInspectorSectionRow(row, section_id="probe", index=0)
    assert widget._primary_text == name
    assert widget._one_line is True

    ascii_key = ConsoleInspectorSection._structural_key((row,), "")
    set_ascii_glyph_mode(False)
    assert ConsoleInspectorSection._structural_key((row,), "") == ascii_key


@pytest.mark.parametrize(
    ("text", "leading", "trailing"),
    [
        ("Changes ▸", "✓", ""),  # declared lead the text does not start with
        ("✓ Changes", "", "▸"),  # declared tail the text does not end with
        ("✓", "✓", "✓"),  # one character cannot be both ends
    ],
)
def test_a_row_refuses_markers_that_are_not_its_ends(text, leading, trailing):
    with pytest.raises(ValueError, match="are not the ends of"):
        InspectorSectionRow(
            row_id="r",
            primary_text=text,
            leading_marker=leading,
            trailing_marker=trailing,
        )
