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
from tldw_chatbook.Chat.console_agent_bridge import SubAgentSummary
from tldw_chatbook.Chat.console_environment_state import (
    _MAX_FILE_ROWS,
    ENV_ROW_BRANCH,
    ENV_ROW_CHANGES,
    ENV_ROW_CHECKS,
    ENV_ROW_LOCAL,
    ENV_ROW_PR,
    MAX_TASK_LIST_ROWS,
    TASKS_ENTRY_ROW_PREFIX,
    TASKS_ROW_HEAD,
    BacklogTaskEntry,
    BranchTaskState,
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
from tldw_chatbook.UI.Console_Modules.agent import (
    _fleet_row_from_handle,
    _fleet_row_from_summary,
)
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_inspector_section import (
    ConsoleInspectorSection,
    ConsoleInspectorSectionRow,
    resolved_primary_text,
)
from tldw_chatbook.Widgets.glyph_fallback import (
    ASCII_GLYPH_FALLBACKS,
    resolve_glyph_text,
    set_ascii_glyph_mode,
)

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


def test_an_app_text_row_declares_no_markers():
    with pytest.raises(ValueError, match="app_text already resolves the whole line"):
        InspectorSectionRow(
            row_id="r", primary_text="✓ Changes", leading_marker="✓", app_text=True
        )


# --- the app's own glyphs, on every row kind ---------------------------------
#
# Review round 1: the fix must not stop any app-authored glyph from resolving.
# These build the Environment and Tasks sections (and fleet rows) across their
# row kinds -- every availability state, long names that force truncation,
# stale rows, the "N more", surface and insert rows, fixed copy such as
# "Settings ▸ Workspaces" -- and require that ASCII mode leaves no glyph from
# the fallback table anywhere outside the user's own substrings.

#: Heads every user-provided string, so it survives truncation and can be
#: told apart from anything the app drew.
_MARK = "◂✓▸●◂"
_LONG = "-a-name-long-enough-that-the-row-must-cut-it"


def _review_states(mark: str) -> dict[str, tuple[InspectorSectionRow, ...]]:
    """Rows of every kind, with each user string starting with ``mark``."""
    git_full = GitEnvState(
        availability=EnvSourceAvailability.OK,
        root="/w",
        branch=f"{mark}feat/task-1{_LONG}",
        upstream="origin/feat",
        ahead=2,
        behind=1,
        adds=40,
        dels=3,
        files=tuple(
            _changed_file(f"{mark}docs/{index}{_LONG}.md")
            for index in range(_MAX_FILE_ROWS + 2)
        ),
        worktree_name=f"{mark}wt",
        stale=True,
    )
    pr_full = PrEnvState(
        availability=EnvSourceAvailability.OK,
        number=7,
        title=f"{mark}Pricing{_LONG}",
        state="OPEN",
        is_draft=True,
        checks=(
            PrCheck(name=f"{mark}lint{_LONG}", conclusion="failure"),
            PrCheck(name="build", conclusion="pending"),
            PrCheck(name="docs", conclusion="success"),
        ),
        stale=True,
    )
    git_ahead = GitEnvState(
        availability=EnvSourceAvailability.OK, root="/w", branch=f"{mark}main", ahead=3
    )
    pending_pr = PrEnvState(
        availability=EnvSourceAvailability.OK,
        number=8,
        title=f"{mark}Docs",
        state="OPEN",
        checks=(PrCheck(name="build", conclusion="pending"),),
    )
    merged_pr = PrEnvState(
        availability=EnvSourceAvailability.OK,
        number=9,
        title=f"{mark}Done",
        state="MERGED",
        merged_at=_NOW,
        checks=(PrCheck(name="build", conclusion="success"),),
    )
    every_env_row = frozenset(
        {ENV_ROW_CHANGES, ENV_ROW_LOCAL, ENV_ROW_BRANCH, ENV_ROW_PR, ENV_ROW_CHECKS}
    )

    def env(git, pr=None, expanded=every_env_row):
        snapshot = EnvironmentSnapshot(git=git, pr=pr or PrEnvState())
        return project_environment_section(snapshot, expanded, now=_NOW).rows

    def tasks(state, expanded=frozenset({TASKS_ROW_HEAD})):
        return project_tasks_section(EnvironmentSnapshot(tasks=state), expanded).rows

    statuses = ("In Progress", "To Do", "Done")
    entries = tuple(
        BacklogTaskEntry(str(index), f"{mark}Task{_LONG}", statuses[index % 3])
        for index in range(MAX_TASK_LIST_ROWS + 2)
    )
    ok = EnvSourceAvailability.OK
    states = {
        f"env-{availability.name.lower()}": env(GitEnvState(availability=availability))
        for availability in EnvSourceAvailability
        if availability is not ok
    }
    states.update({
        "env-full": env(git_full, pr_full),
        "env-ahead-pending": env(git_ahead, pending_pr),
        "env-merged-collapsed": env(git_ahead, merged_pr, frozenset()),
        "tasks-scanning": tasks(TasksEnvState(availability=ok, scanning=True)),
        "tasks-branch-task": tasks(TasksEnvState(
            availability=ok,
            branch_task=BranchTaskState("7", f"{mark}Task", "In Progress", 1, 3),
            entries=entries,
        )),
        "tasks-backlog": tasks(TasksEnvState(availability=ok, entries=entries[:3])),
        "tasks-backlog-collapsed": tasks(
            TasksEnvState(availability=ok, entries=entries[:3]), frozenset()
        ),
    })
    coordinator = FleetCoordinator(max_live=4, clock=time.monotonic)
    handle = coordinator.reserve("find pricing", f"{mark}pricing{_LONG}")
    coordinator.attach_run(handle.handle_id, "run-1")
    (live,) = coordinator.snapshot()
    states["fleet"] = (_fleet_row_from_handle(live, now=time.monotonic()),) + tuple(
        _fleet_row_from_summary(
            SubAgentSummary(
                text=f"{mark}saved{_LONG}",
                status=status,
                run_id=f"run-{status}",
                created_at="2026-09-04T00:00:00+00:00",
                updated_at="2026-09-04T00:01:30+00:00",
            ),
            index,
        )
        for index, status in enumerate(("done", "error", "cancelled", "running"))
    )
    return states


_REVIEW_STATE_IDS = tuple(_review_states(""))


@pytest.mark.parametrize("state", _REVIEW_STATE_IDS)
def test_app_copy_paints_as_it_did_before_in_ascii_mode(ascii_glyphs, state):
    """With user text free of mapped characters, every row resolves exactly
    as the old whole-line conversion did: the fix changes only user text."""
    rows = _review_states("")[state]
    assert rows, f"{state} built no rows"
    for row in rows:
        assert resolved_primary_text(row) == resolve_glyph_text(row.primary_text), (
            row.row_id
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("state", _REVIEW_STATE_IDS)
async def test_no_app_glyph_survives_ascii_mode_outside_user_text(ascii_glyphs, state):
    rows = _review_states(_MARK)[state]
    app = _SectionHost(rows)
    async with app.run_test(size=(80, 120)) as pilot:
        await pilot.pause()
        for row in rows:
            painted = _painted_text(app, _primary_static(app, row.row_id))
            assert painted.count(_MARK) == row.primary_text.count(_MARK), (
                row.row_id,
                painted,
            )
            leftover = painted.replace(_MARK, "")
            assert not [c for c in leftover if c in ASCII_GLYPH_FALLBACKS], (
                row.row_id,
                painted,
            )
