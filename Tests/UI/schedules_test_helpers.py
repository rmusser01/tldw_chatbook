"""Shared stubs, paint oracles and queue waits for the Schedules UI test files.

task-23106 review round (F15): the scheduling-service stub had been
copy-pasted into five test files while ``test_schedules_workbench.py``
already shipped reusable mixins, and the compositor center-probe
re-implemented the shared painted-region oracle. Everything lives here
once now.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

import pytest
from textual.widgets import DataTable
from textual.worker import WorkerCancelled

from tldw_chatbook.Scheduling.services.scheduling_service import SchedulingService


class MockServerClient:
    """Stub server client for test scheduling services."""

    def __init__(self, notifications_service: Any = None) -> None:
        self.notifications_service = notifications_service


class MockSchedulingDB:
    """Stub scheduled-tasks DB for test scheduling services."""

    def __init__(
        self,
        sync_state: dict | None = None,
        conflicts: list | None = None,
        automation_definitions: list[dict] | None = None,
        automation_results: list[dict] | None = None,
        automation_runs: list[dict] | None = None,
    ) -> None:
        self._sync_state = sync_state or {}
        self._conflicts = conflicts or []
        #: task-5 fix round: local automation-definition rows this DB
        #: "contains" -- mirrors the real ScheduledTasksDB surface the
        #: Automations tab now reads (list_automation_definitions et al).
        self._automation_definitions = list(automation_definitions or [])
        #: schedules-handoff PR-6 task 3: `automation_results` rows this DB
        #: "contains" -- the Results tab's `on_mount` calls `list_
        #: automation_results`/`count_unread_results` unconditionally, so
        #: EVERY existing SchedulesWorkbench test built on this fake needs
        #: these even when a test never touches the Results tab.
        self._automation_results = list(automation_results or [])
        #: schedules-redesign PR-1, Task 4: `automation_runs` rows this DB
        #: "contains" -- the definitions detail pane's "Last run"/"Run
        #: count" rows read these (`count_automation_runs`/
        #: `list_automation_runs`).
        self._automation_runs = list(automation_runs or [])

    def get_sync_state(self, owner_id: str):
        return dict(self._sync_state)

    def update_sync_state(self, owner_id: str, **kwargs) -> None:
        self._sync_state.update(kwargs)

    def get_conflicts(self, owner_id: str, primitive=None):
        return self._conflicts

    def list_automation_definitions(self, owner_id=None, lifecycle=None, family=None):
        return [
            dict(row)
            for row in self._automation_definitions
            if (owner_id is None or row.get("owner_id") == owner_id)
            and (lifecycle is None or row.get("lifecycle") == lifecycle)
            and (family is None or row.get("family") == family)
        ]

    def get_automation_definition(self, definition_id: str):
        for row in self._automation_definitions:
            if row.get("id") == definition_id:
                return dict(row)
        return None

    def get_automation_definition_by_server_id(self, owner_id: str, server_id: str):
        for row in self._automation_definitions:
            if row.get("owner_id") == owner_id and row.get("server_id") == server_id:
                return dict(row)
        return None

    def get_pending_mutations(self, owner_id: str, primitive: str | None = None):
        """Stub: no pending mutations (schedules-handoff PR-5 task 7 --
        the detail pane's retry-errors lookup calls this for a
        `to_server_failed` row; unused otherwise)."""
        return []

    def get_pending_mutation_for_local_id(self, local_id: str, primitive: str):
        """Stub: no pending mutation (Task 7 fix round finding 3 --
        owner-agnostic retry-error lookup for a `to_server_failed` row;
        unused otherwise)."""
        return None

    def list_automation_results(
        self,
        owner_id: str | None,
        review_state: str | None = None,
        definition_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ):
        """Stub: mirrors the real `list_automation_results` filter set
        (schedules-handoff PR-6 task 3) -- `owner_id=None` spans every
        owner, matching Task 1's all-owners extension."""
        rows = [
            dict(row)
            for row in self._automation_results
            if (owner_id is None or row.get("owner_id") == owner_id)
            and (review_state is None or row.get("review_state") == review_state)
            and (definition_id is None or row.get("definition_id") == definition_id)
        ]
        rows.sort(key=lambda row: row.get("created_at") or "", reverse=True)
        return rows[offset : offset + limit]

    def count_automation_results(
        self,
        owner_id: str | None,
        review_state: str | None = None,
        definition_id: str | None = None,
    ) -> int:
        """Stub: mirrors the real `count_automation_results` -- the "of N"
        denominator for the capped inbox listing. `_refresh_results_tab`
        calls it unconditionally, so every workbench test built on this
        fake needs it even when it never opens the Results tab.

        `definition_id` (Task 2 seam) added for the definitions detail
        pane's per-definition unread-count row (schedules-redesign PR-1,
        Task 4) -- matched exactly as given, same as the real DB."""
        return len(
            [
                row
                for row in self._automation_results
                if (review_state is None or row.get("review_state") == review_state)
                and (owner_id is None or row.get("owner_id") == owner_id)
                and (definition_id is None or row.get("definition_id") == definition_id)
            ]
        )

    def count_unread_results(
        self, owner_id: str | None, definition_id: str | None = None
    ) -> int:
        """Stub: mirrors the real `count_unread_results` (Results tab
        badge, schedules-handoff PR-6 task 3; `definition_id` filter added
        Task 2/used by Task 4's detail pane)."""
        return self.count_automation_results(
            owner_id, review_state="unread", definition_id=definition_id
        )

    def list_automation_runs(
        self,
        owner_id: str,
        definition_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict]:
        """Stub: mirrors the real `list_automation_runs` (schedules-
        redesign PR-1, Task 4's "Last run" row), newest first by
        `created_at`."""
        rows = [
            dict(row)
            for row in self._automation_runs
            if row.get("owner_id") == owner_id
            and (definition_id is None or row.get("definition_id") == definition_id)
        ]
        rows.sort(key=lambda row: row.get("created_at") or "", reverse=True)
        return rows[offset : offset + limit]

    def count_automation_runs(
        self, definition_id: str, owner_id: str | None = None
    ) -> int:
        """Stub: mirrors the real `count_automation_runs` (schedules-
        redesign PR-1, Task 4's "Run count" row), including the optional
        owner scope the final review's F11 added."""
        return len(
            [
                row
                for row in self._automation_runs
                if row.get("definition_id") == definition_id
                and (owner_id is None or row.get("owner_id") == owner_id)
            ]
        )

    def upsert_automation_definitions_from_server(
        self, owner_id: str, items: list[dict]
    ):
        inserted = 0
        updated = 0
        for item in items:
            server_id = item.get("id")
            if not server_id:
                continue
            existing = next(
                (
                    row
                    for row in self._automation_definitions
                    if row.get("owner_id") == owner_id
                    and row.get("server_id") == server_id
                ),
                None,
            )
            if existing is not None:
                existing.update(item)
                updated += 1
                continue
            local_row = dict(item)
            local_row["id"] = f"local-mirror-{server_id}"
            local_row["server_id"] = server_id
            local_row["owner_id"] = owner_id
            self._automation_definitions.append(local_row)
            inserted += 1
        return {"inserted": inserted, "updated": updated}


class MockSchedulingServiceMixin:
    """Common attributes expected by the SchedulesWorkbench UI.

    Subclass and implement ``list_tasks`` (and whichever mutation methods
    the test drives). ``server_client``/``db`` are class-level defaults;
    assign instance attributes to specialize.
    """

    owner_id = "local"
    server_client = MockServerClient()
    db = MockSchedulingDB()
    sync_engine = None

    def set_owner(self, owner_id: str) -> None:
        self.owner_id = owner_id

    def sync_target_owner_id(self, owner_id: str | None = None) -> str:
        """The real facade's answer when no server is connected.

        Override it in a test that connects one.
        """
        return owner_id if owner_id is not None else self.owner_id

    async def sync_now(self, owner_id: str | None = None):
        return None

    # -- transfer machine facade (schedules-handoff PR-5 task 7) -----------
    #
    # `SchedulesWorkbench._update_transfer_actions` calls `transfer_refusal`
    # on EVERY row selection, so every existing scheduling-service stub
    # needs these even when a test never touches a transfer button.
    # Mirrors the real facade's first gate honestly: no `notifications_
    # service` wired reads as "no server connection is configured" --
    # every button renders disabled-with-reason but nothing crashes. A
    # test that wants transfer buttons enabled overrides this (or wires a
    # `server_client` whose `notifications_service` is not None and
    # overrides `transfer_refusal` to return ``None``).

    def transfer_refusal(self, row: dict, direction: str) -> str | None:
        if getattr(self.server_client, "notifications_service", None) is None:
            return "No server connection is configured."
        return None

    #: Delegates to the REAL implementation rather than restating the
    #: state set (final review I7): `transfer_lock_reason` is a
    #: `@staticmethod` reading only the row dict, so there is nothing to
    #: fake -- and a second copy of the in-flight state list here is
    #: exactly the drift the shared constant was introduced to kill.
    transfer_lock_reason = staticmethod(SchedulingService.transfer_lock_reason)

    def cancel_refusal(self, row: dict) -> str | None:
        """Mirrors the real facade's `cancel_refusal` (Task 7 fix round
        finding 1): honest state-branching, no server-connection gate --
        cancel never needed one."""
        state = row.get("transfer_state")
        if state in ("to_server_pending", "to_server_failed", "from_server_pending"):
            return None
        if state == "to_server_sent":
            return "Too late to cancel -- start a reverse transfer instead."
        return (
            "No transfer in progress on this row -- if it already moved, "
            "start a reverse transfer instead."
        )

    def transfer_warnings(self, row: dict, direction: str) -> list[str]:
        return []

    async def begin_transfer_to_server(self, table_kind: str, row_id: str):
        from types import SimpleNamespace

        return SimpleNamespace(
            status="refused",
            reason="Stub scheduling service: transfer not implemented.",
            row_id=None,
        )

    async def begin_transfer_to_local(self, table_kind: str, row_id: str):
        from types import SimpleNamespace

        return SimpleNamespace(
            status="refused",
            reason="Stub scheduling service: transfer not implemented.",
            row_id=None,
        )

    async def cancel_transfer(self, table_kind: str, row_id: str):
        from types import SimpleNamespace

        return SimpleNamespace(
            status="refused",
            reason="Stub scheduling service: transfer not implemented.",
            row_id=None,
        )


# --- compositor paint oracles ---------------------------------------------
#
# ``Widget.region`` is reported in an UNCLIPPED coordinate space -- a
# widget scrolled out of (or simply clipped inside) a scrollable ancestor
# still has a plausible region the ancestor never paints. Only the
# compositor (``App.get_widget_at``) answers what a live terminal actually
# renders (see lessons-live-verification.md).


def assert_painted_at_own_region(host, widget) -> None:
    """Fail unless the compositor paints ``widget`` at its own top-left."""
    region = widget.region
    try:
        hit_widget, _hit_region = host.get_widget_at(region.x + 1, region.y)
    except Exception as exc:  # textual.errors.NoWidget
        pytest.fail(f"nothing is painted at {widget!r}'s own region {region!r}: {exc}")
    assert hit_widget is widget, (
        f"the compositor paints {hit_widget!r} at {region!r}, not {widget!r} "
        "itself -- the widget's display chain is all-True but it is not "
        "actually visible on screen"
    )


def painted_at_own_center(host, widget) -> bool:
    """Center-probe variant: True when the compositor paints ``widget``
    (or one of its descendants -- Select/TextArea paint through children)
    at the widget's own center cell."""
    region = widget.region
    if region.height <= 0 or region.width <= 0:
        return False
    cx, cy = region.center
    try:
        target, _ = host.get_widget_at(int(cx), int(cy))
    except Exception:
        return False
    return target is widget or widget in list(target.ancestors)


def painted_glyphs_at(host, widget) -> str:
    """Every glyph the compositor paints across ``widget``'s own rows,
    restricted to its own x-range, row-joined.

    The oracle the schedules-UAT-remediation root-causes doc used to
    catch the ``Input``/``Select`` editor-clipping display blocker: a
    focused compact editor's ONE content row IS its value, and the
    `*:focus` outline (or an un-compacted 3-row border) can overwrite
    that row while every structural attribute (``editor.value``,
    ``row.query_one(...) is editor``) stays perfectly correct --
    `test_detail_value_row.py`'s own module contract: "rendered output
    only, never a stored attribute the widget might ignore." Restricting
    to ``widget``'s own x-range (not just its y-rows) keeps a same-row
    sibling -- e.g. a ``DetailValueRow``'s label -- from making a clipped
    editor look painted when it is not.
    """
    region = widget.region
    strips = host.screen._compositor.render_strips()
    lines: list[str] = []
    for y in range(region.y, region.bottom):
        if not 0 <= y < len(strips):
            continue
        cursor = 0
        chars: list[str] = []
        for segment in strips[y]:
            next_cursor = cursor + segment.cell_length
            if cursor < region.right and next_cursor > region.x:
                chars.append(segment.text)
            cursor = next_cursor
        lines.append("".join(chars))
    return "\n".join(lines)


def rendered_row_cells(table, row_index: int = 0) -> list[str]:
    """The cell text a `DataTable` will actually PAINT for one row.

    Routes the stored row through the widget's own
    `_get_row_renderables` -> `default_cell_formatter`, which is where a
    `str` cell gets run through `rich.text.Text.from_markup` and a
    bracket token can be silently eaten (task 6 round 2, D8).

    `get_cell_at()` returns the STORED value and therefore passes whether
    or not the content survives rendering -- the same self-confirming
    shape as the round-1 `TabPane.label` badge test. Assert through here
    whenever the point of the test is that content renders literally.
    """
    return [str(cell) for cell in table._get_row_renderables(row_index).cells]


# --- settling the workbench --------------------------------------------------


async def settle_schedules_workbench(pilot, workbench=None) -> None:
    """Drain the workbench's background work, debounce timer included.

    ``pilot.app.workers.wait_for_complete()`` does NOT cover a pending
    ``set_timer`` callback, and `SchedulesWorkbench.on_mount` arms one: the
    catch-up results pull (`_schedule_catch_up_results_pull`, 0.3 s). Its
    worker ends in `_request_tasks_refresh`, which re-feeds the detail
    pane -- so a test that has painted or pushed a detail pane can have it
    cleared out from under an assertion by a reload landing after the test
    believed the screen was settled.

    redesign PR-4 task 5 hit this in `test_runs_on_dropdown_refusal_
    renders_inline_with_health_reason` and fixed it inline; task 6's
    pushed-pane tests are the second occurrence, which is where a shared
    helper earns its keep (task-5 review's own ruling). Only the
    results-pull timer is stopped -- the queue filter's debounce is
    deliberately driven by the tests that use it.

    Args:
        pilot: The running `Pilot`.
        workbench: The workbench screen; defaults to the app's current
            screen.
    """
    app = pilot.app
    target = workbench if workbench is not None else app.screen
    # Stop the timer before the first drain too: if it fires while the first
    # queue load runs, its pull's refresh replaces that load, and the
    # replacement fetches the definitions a second time.
    _stop_results_pull_timer(target)
    await _drain_workers(app)
    _stop_results_pull_timer(target)
    await pilot.pause()
    await _drain_workers(app)
    await pilot.pause()
    tables = target.query("#scheduling-task-table")
    if tables:
        await _wait_for_table_measure(pilot, tables.first(DataTable), QUEUE_WAIT_TIMEOUT)


def _stop_results_pull_timer(target) -> None:
    timer = getattr(target, "_results_pull_debounce_timer", None)
    if timer is not None:
        timer.stop()
        target._results_pull_debounce_timer = None


async def _drain_workers(app) -> None:
    """`app.workers.wait_for_complete()`, minus one false failure.

    Queue refreshes share an exclusive worker group, so a refresh that
    starts while an earlier load runs cancels that load, and
    `wait_for_complete` re-raises the cancellation as `WorkerCancelled`.
    The catch-up results pull does exactly that to a slow mount load
    (TASK-47811: 4 failures in three `-n 4` runs of the Schedules files,
    and on dev too). A superseded read is finished work, so this skips
    cancelled workers and, when a read in `_SUPERSEDED_READ_GROUPS` is
    cancelled while waited for, waits again for the one that replaced it.
    Any other cancelled worker (a save, a delete, a transfer) still
    raises `WorkerCancelled`, and it waits worker by worker, so a worker
    that fails still raises `WorkerFailed` (lessons-testing-evidence.md,
    the Console agent rail entry).
    """
    async with asyncio.timeout(QUEUE_WAIT_TIMEOUT):
        superseded = True
        while superseded:
            superseded = False
            for worker in [w for w in app.workers if not w.is_cancelled]:
                try:
                    await worker.wait()
                except WorkerCancelled:
                    if worker.group not in _SUPERSEDED_READ_GROUPS:
                        raise
                    superseded = True


# --- waiting for the queue ---------------------------------------------------

#: `SchedulesWorkbench._request_tasks_refresh`'s worker group: `on_mount` and
#: every later refresh run `load_tasks` there, and the table is painted at its end.
QUEUE_LOAD_GROUP = "schedules-load-tasks"

#: The workbench's exclusive read groups, where a newer request is meant to
#: cancel the older one ("latest selection wins"). `_drain_workers` treats a
#: cancellation as finished work only here.
_SUPERSEDED_READ_GROUPS = frozenset(
    {QUEUE_LOAD_GROUP, "schedules-load-queue-definition-detail"}
)

#: Liveness bound only: the waits below end on state, and this just stops a
#: load that never lands from hanging the run.
QUEUE_WAIT_TIMEOUT = 30.0


async def _poll_until(
    condition: Callable[[], bool], describe: Callable[[], str], timeout: float
) -> None:
    """Return once ``condition()`` holds; fail with ``describe()`` after ``timeout``.

    Polls with `asyncio.sleep`, not `pilot.pause()`: each pause walks every
    node, and that loop CPU starves the load's `asyncio.to_thread` hops of
    the GIL (lessons-testing-evidence.md, TASK-36530).
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not condition():
        if loop.time() > deadline:
            pytest.fail(f"not reached within {timeout}s: {describe()}")
        await asyncio.sleep(0.01)


async def wait_for_screen(pilot, screen_type: type) -> None:
    """Wait until a ``screen_type`` is the current screen, and mounted.

    One `pilot.pause()` can return before a button press has closed one modal
    and opened the next: on a loaded machine the chooser was still current
    (TASK-49470).

    Args:
        pilot: The running `Pilot`.
        screen_type: The screen class to wait for.
    """
    await _poll_until(
        lambda: (
            isinstance(pilot.app.screen, screen_type) and pilot.app.screen.is_mounted
        ),
        lambda: f"screen={pilot.app.screen!r} (want {screen_type.__name__})",
        QUEUE_WAIT_TIMEOUT,
    )
    await pilot.pause()


async def wait_for_schedules_queue(
    pilot, rows: int, *, timeout: float = QUEUE_WAIT_TIMEOUT
) -> DataTable:
    """Wait until the workbench's queue load has finished with ``rows`` rows.

    `SchedulesWorkbench.on_mount` starts `load_tasks` on a worker, so the
    rows arrive some time after `push_screen` returns. One `pilot.pause()`
    was enough on an idle machine only: at `-n 4` under load the table
    still had 0 rows (TASK-47811). This waits on the load itself: no
    `QUEUE_LOAD_GROUP` worker of the current screen is pending or running
    (a successful or a failed load), and the table holds ``rows`` rows.

    Args:
        pilot: The running `Pilot`, with the workbench as the current screen.
        rows: The row count the finished load paints.
        timeout: Liveness bound in seconds.

    Returns:
        The queue `DataTable`.
    """
    screen = pilot.app.screen
    table = screen.query_one("#scheduling-task-table", DataTable)

    def loading() -> list:
        return [
            worker
            for worker in pilot.app.workers
            if worker.node is screen
            and worker.group == QUEUE_LOAD_GROUP
            and not worker.is_finished
        ]

    await _poll_until(
        lambda: not loading() and table.row_count == rows,
        lambda: f"queue rows={table.row_count} (want {rows}), loading={loading()}",
        timeout,
    )
    await _wait_for_table_measure(pilot, table, timeout)
    return table


async def _wait_for_table_measure(pilot, table: DataTable, timeout: float) -> None:
    """Wait until ``table`` has sized its columns to its rows, then repaint.

    `DataTable.add_row` only marks the table dirty; the table measures new
    cells into its column widths on its own `Idle` event, and one
    `pilot.pause()` can repaint before that runs. The Title column then
    painted at its header's width, so a row read `Night` instead of
    `Nightly check` (TASK-47811: the 80x24 floor test, 2 of 5 serial runs
    of its file). The flags are Textual 8's own pending-work markers.
    """
    await _poll_until(
        lambda: not table._require_update_dimensions and not table._updated_cells,
        lambda: "the queue table has not measured its rows yet",
        timeout,
    )
    await pilot.pause()


async def select_schedules_row(
    pilot, index: int = 0, *, workbench=None, timeout: float = QUEUE_WAIT_TIMEOUT
) -> None:
    """Put the queue cursor on row ``index`` and wait for the workbench to follow.

    The detail and inspector panes follow the cursor in the screen's
    `RowHighlighted` handler, which records the row in `_selected_row_id`;
    a bubbled message can still be queued after one `pilot.pause()`. Load
    the queue first (`wait_for_schedules_queue`): the row must exist.

    Args:
        pilot: The running `Pilot`.
        index: The queue row to select.
        workbench: The workbench screen; defaults to the app's current screen.
        timeout: Liveness bound in seconds.
    """
    screen = workbench if workbench is not None else pilot.app.screen
    table = screen.query_one("#scheduling-task-table", DataTable)
    assert index < table.row_count, f"row {index} is not loaded ({table.row_count} rows)"
    expected = screen._visible_rows[index].row_id
    table.cursor_coordinate = (index, 0)
    await _poll_until(
        lambda: table.cursor_row == index and screen._selected_row_id == expected,
        lambda: (
            f"cursor_row={table.cursor_row} (want {index}), selected="
            f"{screen._selected_row_id!r} (want {expected!r})"
        ),
        timeout,
    )
    await pilot.pause()
