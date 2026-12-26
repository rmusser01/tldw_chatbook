"""Current Runs view owns publication of native interval reads (TASK-37267)."""

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from textual.timer import Timer
from textual.widgets import Button, Input, ListView, Select, Static

from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Research_Interop.local_research_service import LocalResearchService
from tldw_chatbook.Research_Interop.research_scope_service import ResearchScopeService
from tldw_chatbook.Research_Workspace.chat_models import ResearchSourceVersionRef
from tldw_chatbook.Research_Workspace.contracts import QualifiedWorkspaceRef
from tldw_chatbook.Research_Workspace.deep_research_context import ResearchLaunchContext
from tldw_chatbook.UI.Navigation.pending_handoff_store import (
    HandoffChannel,
    PendingHandoffStore,
)
from tldw_chatbook.UI.Research_Window import ResearchWindow
from tldw_chatbook.UI.Screens.research_screen import ResearchScreen
from tldw_chatbook.tldw_api.exceptions import APIResponseError


async def _until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


def _text(window, selector="#research-run-detail"):
    return str(window.query_one(selector, Static).render())


def _record(request, name, value):
    request.node.user_properties.append((name, value))


def _snapshot(window):
    view = window.query_one("#research-run-list", ListView)
    return {
        "source": window.current_source,
        "select": window.query_one("#research-source-select", Select).value,
        "selected": None if window.selected_run is None else window.selected_run["id"],
        "highlighted": None
        if view.highlighted_child is None
        else view.highlighted_child.id,
        "detail": _text(window),
        "selection_revision": getattr(window, "_selection_revision", None),
        "list_owner": id(view),
        "detail_owner": id(window.query_one("#research-run-detail", Static)),
    }


class _Harness(ConsolidatedCSSApp):
    CSS_PATH = list(APP_STYLESHEETS)

    def __init__(self, scope, local):
        super().__init__()
        self.context = SimpleNamespace(
            research_scope_service=scope, local_research_service=local
        )

    async def on_mount(self):
        await self.push_screen(ResearchScreen(self.context))


class _HeldRead:
    """Hold the actual scope return, after SQLite has freed its executor."""

    def __init__(self, scope, monkeypatch):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.calls = []
        original = scope.get_run

        async def read(run_id, *, mode=None):
            result = await original(run_id, mode=mode)
            task = asyncio.current_task()
            self.calls.append(
                {
                    "id": run_id,
                    "mode": str(mode),
                    "result_id": result["id"],
                    "task": task.get_name(),
                    "coroutine": task.get_coro().__qualname__,
                }
            )
            if run_id == "run-a" and not self.entered.is_set():
                self.entered.set()
                try:
                    await self.release.wait()
                finally:
                    self.finished.set()
            return result

        monkeypatch.setattr(scope, "get_run", read)

    async def wait(self):
        await asyncio.wait_for(self.entered.wait(), 8)
        assert self.calls[0]["result_id"] == "run-a"
        assert self.calls[0]["coroutine"] == "Timer._run_timer"

    async def finish(self):
        self.release.set()
        if self.entered.is_set():
            await asyncio.wait_for(self.finished.wait(), 8)
        # The caller publishes synchronously after this return; let it finish.
        await asyncio.sleep(0)


@asynccontextmanager
async def _mounted(tmp_path, *, server=None, status="running"):
    local = LocalResearchService(tmp_path / "research.sqlite3")
    local.create_run(
        id="run-a",
        query="LOCAL A ALPHA",
        status=status,
        control_state="running",
        progress_message="A initial progress",
    )
    local.create_run(id="run-b", query="LOCAL B BRAVO", status="draft")
    for run_id, content in (("run-a", "A owned report"), ("run-b", "B owned report")):
        local.save_artifact(
            run_id,
            artifact_name="report.md",
            content_type="text/markdown",
            content=content,
        )
        local.record_run_event(
            run_id, "payload_control", {"progress_message": f"{run_id} owned event"}
        )
    scope = ResearchScopeService(local_service=local, server_service=server)
    app = _Harness(scope, local)
    try:
        async with app.run_test(size=(160, 50)) as pilot:
            window = app.screen.query_one("#research-window")
            await window.load_runs("local")
            yield pilot, window, scope, local
    finally:
        local.close()


async def _select(pilot, window, run_id):
    view = window.query_one("#research-run-list", ListView)
    view.focus()
    view.index = next(
        i for i, row in enumerate(view.children) if row.id == f"research-run-{run_id}"
    )
    await pilot.press("enter")
    await _until(
        lambda: window.selected_run is not None and window.selected_run["id"] == run_id
    )
    assert view.highlighted_child.id == f"research-run-{run_id}"


async def _source(pilot, window, source):
    select = window.query_one("#research-source-select", Select)
    select.focus()
    await pilot.press("enter", "down" if source == "server" else "up", "enter")
    await _until(
        lambda: select.value == source
        and window.current_source == source
        and window.status_message != ""
    )


async def _payload(window, run_id):
    await window.load_selected_run_bundle()
    await window.watch_selected_run_events()
    assert window.current_bundle["run"]["id"] == run_id
    assert window.current_artifact["content"] == (
        "A owned report" if run_id == "run-a" else "B owned report"
    )
    return window.current_bundle, window.current_artifact, window.event_log_entries


@pytest.mark.asyncio
@private_profile_test
async def test_runs_loads_default_and_explicit_artifacts_from_sqlite(
    request, tmp_path, monkeypatch
):
    async with _mounted(tmp_path, status="completed") as (pilot, window, _, local):
        local.save_artifact(
            "run-a",
            artifact_name="evidence.txt",
            content_type="text/plain",
            content="Evidence from A only",
        )
        reads = []
        get_artifact = local.get_artifact

        def record_read(run_id, artifact_name):
            reads.append((run_id, artifact_name, threading.get_ident()))
            return get_artifact(run_id, artifact_name)

        monkeypatch.setattr(local, "get_artifact", record_read)
        await _select(pilot, window, "run-a")
        artifact_name = window.query_one("#research-artifact-name", Input)
        artifact_detail = "#research-artifact-detail"

        window.query_one("#research-load-bundle", Button).press()
        await _until(lambda: "A owned report" in _text(window, artifact_detail))
        assert artifact_name.value == "report.md"
        assert window.current_bundle["run"]["id"] == "run-a"

        artifact_name.value = "evidence.txt"
        window.query_one("#research-load-artifact", Button).press()
        await _until(lambda: "Evidence from A only" in _text(window, artifact_detail))
        assert window.current_artifact["run_id"] == "run-a"
        assert window.current_artifact["artifact_name"] == "evidence.txt"

        artifact_name.value = "missing.txt"
        window.query_one("#research-load-artifact", Button).press()
        await _until(lambda: _text(window, artifact_detail) == "No artifact loaded.")
        assert window.current_artifact is None

        with pytest.raises(ValueError, match="Server research backend is unavailable"):
            await window.controller.get_artifact("server", "run-a", "report.md")
        assert window.current_source == "local"
        assert [(run_id, name) for run_id, name, _ in reads] == [
            ("run-a", "report.md"),
            ("run-a", "evidence.txt"),
            ("run-a", "missing.txt"),
        ]
        assert all(thread_id != threading.get_ident() for _, _, thread_id in reads)


@pytest.mark.asyncio
@private_profile_test
async def test_refresh_preserves_newer_run_selection(request, tmp_path, monkeypatch):
    """An older A tick cannot retarget selected B or attach B payload to A."""
    async with _mounted(tmp_path) as (pilot, window, scope, _local):
        held = _HeldRead(scope, monkeypatch)
        try:
            await _select(pilot, window, "run-a")
            await held.wait()
            before = _snapshot(window)
            await _select(pilot, window, "run-b")
            payload = await _payload(window, "run-b")
            selected = _snapshot(window)
            assert "LOCAL B BRAVO" in selected["detail"]
            await held.finish()
            final = _snapshot(window)
            _record(
                request,
                "publication",
                json.dumps(
                    dict(
                        before=before, selected=selected, final=final, reads=held.calls
                    )
                ),
            )
            assert final["selected"] == "run-b"
            assert final["highlighted"] == "research-run-run-b"
            assert "LOCAL B BRAVO" in final["detail"]
            assert window._selected_run_id() == "run-b"
            assert window.current_bundle is payload[0]
            assert window.current_artifact is payload[1]
            assert window.event_log_entries is payload[2]
            assert "B owned report" in _text(window, "#research-artifact-detail")
            assert "run-b owned event" in _text(window, "#research-event-log")
            assert final["list_owner"] == before["list_owner"]
            assert final["detail_owner"] == before["detail_owner"]
        finally:
            await held.finish()


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("return_local", [False, True], ids=["server", "source-aba"])
async def test_local_refresh_cannot_restore_a_departed_source(
    request, tmp_path, monkeypatch, return_local
):
    """A Local tick loses authority on departure, including Local→Server→Local."""
    async with _mounted(tmp_path) as (pilot, window, scope, local):
        held = _HeldRead(scope, monkeypatch)
        try:
            await _select(pilot, window, "run-a")
            await held.wait()
            before = _snapshot(window)
            await _source(pilot, window, "server")
            departed = _snapshot(window)
            assert departed["selected"] is None
            if return_local:
                await _source(pilot, window, "local")
                await _until(
                    lambda: len(
                        window.query_one("#research-run-list", ListView).children
                    )
                    == 2
                )
                await _select(pilot, window, "run-a")
                # The old tick has already fetched the initial progress. A later
                # native selection sees a distinct, real committed record.
                await scope.pause_run("run-a", mode="local")
                await window.load_runs("local")
                await _select(pilot, window, "run-a")
                assert local.get_run("run-a")["control_state"] == "paused"
                assert window.selected_run["control_state"] == "paused"
                await _payload(window, "run-a")
            current = _snapshot(window)
            await held.finish()
            final = _snapshot(window)
            _record(
                request,
                "publication",
                json.dumps(
                    dict(
                        before=before,
                        departed=departed,
                        current=current,
                        final=final,
                        reads=held.calls,
                    )
                ),
            )
            if return_local:
                assert final["selected"] == "run-a"
                assert window.selected_run["control_state"] == "paused"
                assert "Control: paused" in final["detail"]
                assert window.current_artifact["content"] == "A owned report"
            else:
                assert final["selected"] is None
                with pytest.raises(ValueError, match="No research run"):
                    window._selected_run_id()
                assert "LOCAL A ALPHA" not in final["detail"]
                assert window.current_bundle is None
        finally:
            await held.finish()


class _EmptyServer:
    async def list_runs(self, **_kwargs):
        return []


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("available", [False, True], ids=["unavailable", "empty"])
async def test_source_switch_clears_previous_detail(request, tmp_path, available):
    """Both catalog outcomes paint empty detail, then later valid selection works."""
    async with _mounted(tmp_path, server=_EmptyServer() if available else None) as (
        pilot,
        window,
        _scope,
        _local,
    ):
        await _select(pilot, window, "run-b")
        await _payload(window, "run-b")
        await _source(pilot, window, "server")
        empty = _snapshot(window)
        _record(request, "empty_projection", json.dumps(empty))
        assert empty["selected"] is None
        assert empty["detail"] == "No research run selected."
        assert not window.query_one("#research-run-list", ListView).children
        assert window.current_bundle is None
        assert window.current_artifact is None
        assert window.event_log_entries == []
        await _source(pilot, window, "local")
        await _select(pilot, window, "run-b")
        assert "LOCAL B BRAVO" in _text(window)
        assert window._selected_run_id() == "run-b"


@pytest.mark.asyncio
@private_profile_test
async def test_native_refresh_updates_progress_and_retains_current_payload(
    request, tmp_path, monkeypatch
):
    """A still-current tick publishes real SQLite progress without discarding payload."""
    async with _mounted(tmp_path) as (pilot, window, scope, local):
        await _select(pilot, window, "run-a")
        payload = await _payload(window, "run-a")
        local.update_run_progress(
            "run-a", phase="collecting", progress_message="A new SQLite progress"
        )
        held = _HeldRead(scope, monkeypatch)
        try:
            await held.wait()
            await held.finish()
            await _until(lambda: "A new SQLite progress" in _text(window))
            _record(
                request,
                "ordinary_refresh",
                json.dumps(dict(state=_snapshot(window), reads=held.calls)),
            )
            assert window.selected_run["progress_message"] == "A new SQLite progress"
            assert window.current_bundle is payload[0]
            assert window.current_artifact is payload[1]
            assert window.event_log_entries is payload[2]
            assert "A owned report" in _text(window, "#research-artifact-detail")
            assert "run-a owned event" in _text(window, "#research-event-log")
        finally:
            await held.finish()


class _RunningServer:
    async def list_runs(self, **_kwargs):
        return [{"id": "server-run", "query": "SERVER DELTA", "status": "running"}]


@pytest.mark.asyncio
@private_profile_test
async def test_native_refresh_skips_terminal_and_server_selections(
    request, tmp_path, monkeypatch
):
    """Observe real interval completion; neither skip branch may issue a read."""
    async with _mounted(tmp_path, server=_RunningServer(), status="completed") as (
        pilot,
        window,
        scope,
        _local,
    ):
        ticks, reads = [], []
        original_tick, original_read = Timer._tick, scope.get_run

        async def tick(timer, **kwargs):
            await original_tick(timer, **kwargs)
            if getattr(timer._callback, "__self__", None) is window:
                ticks.append(_snapshot(window))

        async def read(run_id, *, mode=None):
            reads.append((run_id, str(mode)))
            return await original_read(run_id, mode=mode)

        monkeypatch.setattr(Timer, "_tick", tick)
        monkeypatch.setattr(scope, "get_run", read)
        await _select(pilot, window, "run-a")
        await _until(lambda: any(t["selected"] == "run-a" for t in ticks))
        assert window.selected_run["status"] == "completed"
        assert reads == []
        await _source(pilot, window, "server")
        await _select(pilot, window, "server-run")
        await _until(lambda: any(t["selected"] == "server-run" for t in ticks))
        _record(request, "skipped_ticks", json.dumps(dict(ticks=ticks, reads=reads)))
        assert reads == []
        assert window.selected_run["status"] == "running"
        assert window._selected_run_id() == "server-run"
        assert "SERVER DELTA" in _text(window)


LAUNCHES = HandoffChannel.RESEARCH_RUN_TARGET


def _launch_app(tmp_path, monkeypatch, *, earlier=6, staged=True):
    """A profile with earlier runs and one staged, not yet started launch."""
    local = LocalResearchService(tmp_path / "research.sqlite3")
    for index in range(earlier):
        local.create_run(query=f"earlier {index}")
    ref = QualifiedWorkspaceRef("local", "workspace")
    source = ResearchSourceVersionRef(ref, "source", "43", "document", 2, 5, ("fts",))
    context = ResearchLaunchContext(
        ref, "launched-run", (source,), "What?", "2026-11-24T20:00:00Z"
    )
    local.create_run(
        id=context.launch_id,
        query=context.query,
        chat_handoff={"research_workspace": context.to_payload()},
    )
    scope = ResearchScopeService(local_service=local, server_service=_EmptyServer())
    app = _Harness(scope, local)
    app.context.pending_handoffs = PendingHandoffStore()
    app.launch = context.target(context.launch_id)
    if staged:
        app.context.pending_handoffs.stage(LAUNCHES, app.launch)
    starts = []
    monkeypatch.setattr(
        ResearchWindow, "_start_local_engine", lambda _window, run: starts.append(run)
    )
    return app, scope, local, starts


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("attempt", range(5))
async def test_a_launch_opens_and_starts_among_earlier_runs(
    request, tmp_path, monkeypatch, attempt
):
    """The chooser's own first load cannot break or replace the launched run."""
    app, _scope, local, starts = _launch_app(tmp_path, monkeypatch)
    try:
        async with app.run_test(size=(160, 50)) as pilot:
            await _until(lambda: starts or app._notifications)
            window = app.screen.query_one(ResearchWindow)
            chooser = window.query_one("#research-source-select", Select)
            # However late the chooser's initial event lands, the run stays open.
            window.post_message(Select.Changed(chooser, "local"))
            await pilot.pause(0.3)
            run_list = window.query_one("#research-run-list", ListView)
            rows = run_list.children
            assert run_list.highlighted_child.id == "research-run-launched-run"
            assert starts == ["launched-run"]
            assert window.selected_run["id"] == "launched-run"
            assert len(rows) == len({row.id for row in rows}) == 7
            assert not app.context.pending_handoffs.has_pending(LAUNCHES)
            assert not list(app._notifications)
    finally:
        local.close()


@pytest.mark.asyncio
@private_profile_test
async def test_opening_runs_keeps_its_load_status_and_the_users_place(
    request, tmp_path, monkeypatch
):
    app, _scope, local, _starts = _launch_app(tmp_path, monkeypatch, staged=False)
    try:
        async with app.run_test(size=(160, 50)) as pilot:
            window = app.screen.query_one(ResearchWindow)
            run_list = window.query_one("#research-run-list", ListView)
            await _until(lambda: len(run_list.children) == 7)
            await pilot.pause(0.2)
            assert window.status_message == "Loaded 7 local research run(s)."
            window.query_one("#research-rounds-select", Select).value = 3
            await _until(lambda: window.status_message.startswith("Rounds: 3"))
            window.query_one("#research-policy-select", Select).value = "web_only"
            await _until(lambda: window.status_message == "Source policy: web_only")

            window.select_run(window.runs[3])
            await pilot.pause()
            assert run_list.index == 3
            run_list.index = 5
            window._set_selected_run(dict(window.runs[3]), reset_payload_state=False)
            await pilot.pause()
            assert run_list.index == 5  # A progress refresh does not move the user.
            await window.load_runs("local")
            assert run_list.index == 3
    finally:
        local.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_source_chosen_during_a_launch_wins_and_keeps_the_launch(
    request, tmp_path, monkeypatch
):
    app, scope, local, starts = _launch_app(tmp_path, monkeypatch, staged=False)
    entered, release, list_runs = asyncio.Event(), asyncio.Event(), scope.list_runs

    async def held_list(*, mode=None, **kwargs):
        rows = await list_runs(mode=mode, **kwargs)
        if str(mode) == "local" and not release.is_set():
            entered.set()
            await release.wait()
        return rows

    try:
        async with app.run_test(size=(160, 50)) as pilot:
            window = app.screen.query_one(ResearchWindow)
            await _until(
                lambda: len(window.query("#research-run-list > ListItem")) == 7
            )
            monkeypatch.setattr(scope, "list_runs", held_list)
            app.context.pending_handoffs.stage(LAUNCHES, app.launch)
            app.screen.on_screen_resume()
            await asyncio.wait_for(entered.wait(), 8)
            window.query_one("#research-source-select", Select).value = "server"
            # A plain sleep: the window's own queue may be waiting its turn to load.
            await asyncio.sleep(0.2)
            release.set()
            await _until(lambda: not window.query("#research-run-list > ListItem"))
            await pilot.pause(0.5)
            assert window.current_source == "server"
            assert window.selected_run is None and starts == []
            assert not window.query_one("#research-run-list", ListView).children

            await app.switch_screen(ResearchScreen(app.context))
            await _until(lambda: starts == ["launched-run"])
            window = app.screen.query_one(ResearchWindow)
            assert window.selected_run["id"] == "launched-run"
    finally:
        release.set()
        local.close()


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize(
    ("failure", "notice", "retried"),
    [
        ("deleted", "no longer available", False),
        ("other launch", "different workspace launch", False),
        ("server refused", "could not open", False),
        ("connection", "could not open", True),
    ],
)
async def test_only_a_retryable_launch_is_offered_again(
    request, tmp_path, monkeypatch, failure, notice, retried
):
    app, scope, local, starts = _launch_app(tmp_path, monkeypatch, earlier=1)
    if failure == "deleted":
        local.delete_run("launched-run")
    elif failure == "other launch":
        plain = local.create_run(query="What?")
        get_run = scope.get_run

        async def read(_run_id, *, mode=None):
            return await get_run(plain["id"], mode=mode)

        monkeypatch.setattr(scope, "get_run", read)
    else:
        error = (
            APIResponseError(404, "missing")
            if failure == "server refused"
            else ConnectionError()
        )

        async def fail(*_args, **_kwargs):
            raise error

        monkeypatch.setattr(scope, "get_run", fail)
    try:
        async with app.run_test(size=(160, 50)) as pilot:
            await _until(lambda: list(app._notifications))
            await pilot.pause(0.1)
            assert notice in next(iter(app._notifications)).message
            assert app.context.pending_handoffs.has_pending(LAUNCHES) is retried
            assert starts == []
    finally:
        local.close()


@pytest.mark.asyncio
@private_profile_test
async def test_run_text_is_shown_literally(request, tmp_path):
    async with _mounted(tmp_path) as (pilot, window, _scope, local):
        local.create_run(id="run-c", query="[TODO] why [/b] fails", status="draft")
        local.update_run_progress("run-c", progress_message="step [/x] [one]")
        await window.load_runs("local")
        await _select(pilot, window, "run-c")
        row = window.query_one("#research-run-run-c Static", Static)
        assert str(row.render()) == "[TODO] why [/b] fails"
        assert "[TODO] why [/b] fails" in _text(window)
        assert "step [/x] [one]" in _text(window)
        window._append_event_log_entry("event [/x] [two]")
        assert "event [/x] [two]" in _text(window, "#research-event-log")
        window.query_one("#research-followup-answer", Static).update(
            "[insufficient evidence] [/x]"
        )
        assert _text(window, "#research-followup-answer") == (
            "[insufficient evidence] [/x]"
        )
