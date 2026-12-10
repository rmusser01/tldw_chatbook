"""Session Git shows what changed (TASK-34000.30, N-36 UI).

Session Git listed "EDITED README.md · READY TO STAGE" and offered Stage,
bulk actions and Confirm commit with no way to see a diff. The panel cases
mount the real panel with the production stylesheet. The workspace cases
mount the real Folder files workspace: over a real ``git`` repository in
``tmp_path`` (private HOME, no global or system config) where the diff
itself is the claim, and over the suite's real-signature git service fake,
with a gated ``start_diff``, where only the presentation's lifetime is.

Every import of a module this task adds sits inside the test that needs it,
so each node fails on its own on a tree without it (pre-flight ruling R5).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Button, ListView, Static, TextArea
from textual.worker import WorkerState

from Tests.Notes.test_file_notes_git_integration import _disposable_repository
from Tests.UI.test_library_file_notes_git import (
    _PanelHarness,
    _RemountWorkspaceHarness,
    _WorkspaceHarness,
    _open_git_and_stage_one,
    _open_guarded_commit_form,
    _review_guarded_commit,
    _row,
    _show_manage,
    _status,
    _text,
    _wait_for_current_git_row_projection,
    _wait_until,
    _workspace_fixture,
)
from tldw_chatbook.Notes.file_notes_git_service import FileNotesGitService
from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
from tldw_chatbook.Notes.file_notes_session_owner import (
    FileNotesSessionOwner,
    SessionChange,
)
from tldw_chatbook.Widgets.Library.library_file_notes_git_panel import (
    LibraryFileNotesGitPanel,
)
from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
    LibraryFileNotesWorkspace,
)


#: Real git runs several children per diff; give it room on a loaded runner.
_GIT_ATTEMPTS = 500
_ESCAPE = chr(0x1B)


class _DiffPanelHarness(_PanelHarness):
    def on_library_file_notes_git_panel_diff_requested(
        self, message: LibraryFileNotesGitPanel.DiffRequested
    ) -> None:
        self.messages.append(message)


@pytest.mark.asyncio
async def test_view_diff_asks_for_each_side_the_selected_row_has() -> None:
    """AC#7 (+ pre-flight R4 ruling): unstaged rows ask for the worktree side,
    mixed rows for both, a conflict row for the worktree side (Git shows the
    unmerged diff). RED on dev: NoMatches for the View diff button."""
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _DiffPanelHarness(panel)
    async with app.run_test(size=(120, 40)) as pilot:
        panel.render_status(
            _status(
                _row("unstaged", group_id=4, stage_action="stage"),
                _row("owned_newer_edits", group_id=8, stage_action="stage_update"),
                _row("conflict", group_id=9, disabled_reason="Git conflict"),
            )
        )
        await _wait_until(
            pilot,
            lambda: len(panel.query(".file-notes-git-row")) == 3,
            "rows did not mount",
        )
        view = panel.query_one("#file-notes-git-view-diff-selected", Button)
        # Rows mounting is not the selection settling: wait for the offer
        # (it flaked 1 in 4 on a loaded host as a bare read).
        await _wait_until(
            pilot, lambda: view.display and not view.disabled, "View diff not offered"
        )
        view.press()
        await _wait_until(pilot, lambda: bool(app.messages), "no DiffRequested")
        assert (app.messages[-1].group_id, app.messages[-1].sides) == (4, (False,))
        assert app.messages[-1].label == "note-4.md"

        rows = panel.query_one("#file-notes-git-rows", ListView)
        rows.focus()
        await pilot.press("down")
        await _wait_until(
            pilot, lambda: panel.selected_group_id == 8, "row 8 not selected"
        )
        view.press()
        await _wait_until(pilot, lambda: len(app.messages) == 2, "no second request")
        assert (app.messages[-1].group_id, app.messages[-1].sides) == (8, (True, False))

        await pilot.press("down")
        await _wait_until(
            pilot, lambda: panel.selected_group_id == 9, "row 9 not selected"
        )
        await _wait_until(
            pilot,
            lambda: view.display and not view.disabled,
            "View diff not offered for the conflict row",
        )
        view.press()
        await _wait_until(pilot, lambda: len(app.messages) == 3, "no conflict request")
        assert (app.messages[-1].group_id, app.messages[-1].sides) == (9, (False,))


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ("nested_repository", "Nested repository unsupported"),
        ("unsupported", "Symlink endpoints are unsupported"),
    ],
)
@pytest.mark.asyncio
async def test_a_row_git_cannot_diff_says_why_in_place_of_view_diff(
    state, reason
) -> None:
    """Pre-flight R4 ruling: ``nested_repository`` and ``unsupported`` rows
    show a one-line reason where View diff would be. RED on dev: NoMatches."""
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _DiffPanelHarness(panel)
    async with app.run_test(size=(120, 40)) as pilot:
        panel.render_status(_status(_row(state, group_id=5, disabled_reason=reason)))
        await _wait_until(
            pilot, lambda: panel.selected_group_id == 5, "row 5 not selected"
        )
        await pilot.pause()
        assert not panel.query_one("#file-notes-git-view-diff-selected", Button).display
        line = panel.query_one("#file-notes-git-view-diff-reason", Static)
        assert line.display
        assert _text(line) == f"Diff unavailable — {reason}"
        assert line.region.height == 1


@pytest.mark.asyncio
async def test_focus_leaves_view_diff_when_the_row_stops_having_a_diff() -> None:
    """A refresh that turns the focused row clean hides View diff; focus must
    not stay on the hidden button. RED on dev: NoMatches."""
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _DiffPanelHarness(panel)
    async with app.run_test(size=(120, 40)) as pilot:
        panel.render_status(_status(_row("unstaged", group_id=3, stage_action="stage")))
        view = panel.query_one("#file-notes-git-view-diff-selected", Button)
        await _wait_until(
            pilot, lambda: view.display and not view.disabled, "View diff not shown"
        )
        view.focus()
        await _wait_until(pilot, lambda: view.has_focus, "View diff not focused")
        panel.render_status(_status(_row("clean", group_id=3)))
        await _wait_until(
            pilot,
            lambda: not view.display and app.focused is not view,
            "focus stayed on a hidden View diff",
        )
        focused = app.focused
        assert focused is not None and all(
            node.display for node in focused.ancestors_with_self if hasattr(node, "display")
        )


def test_dialog_text_heads_each_side_and_says_when_it_was_shortened() -> None:
    """The dialog's text: one heading per side, a shortened diff says so, an
    unavailable side shows its reason, and a hand-built diff carrying a raw
    ESC is still made visible. RED on dev: ModuleNotFoundError."""
    from tldw_chatbook.Notes.file_notes_git_diff import SessionGitDiff
    from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
        session_git_diff_text,
    )

    text = session_git_diff_text(
        (
            SessionGitDiff(True, "ready", text="+staged line\n", shortened=True),
            SessionGitDiff(False, "unavailable", message="Nested repository unsupported"),
            SessionGitDiff(False, "ready", text=f"+{_ESCAPE}[2J\n"),
        )
    )
    assert text.startswith("Staged changes — shortened to the display limit\n")
    assert "+staged line" in text
    assert "Unstaged changes\nNested repository unsupported" in text
    assert _ESCAPE not in text and "+\\" + "x1b[2J" in text


async def _real_git_workspace(
    tmp_path: Path,
    edits: dict[str, tuple[str, str]],
    *,
    staged: tuple[str, ...] = (),
) -> tuple[FileNotesSessionOwner, FileNotesGitService, FileNotesReplica, LibraryFileNotesWorkspace]:
    """A trusted Folder files workspace over a real repository.

    Each ``edits`` file is committed with its old text, then rewritten with
    its new text; ``staged`` files are then staged outside Chatbook. The
    session recorded each edit, in order (group ids 1..n).
    """
    repository = _disposable_repository(tmp_path)
    root = repository.path
    for name, (old, _new) in edits.items():
        (root / name).write_text(old, encoding="utf-8")
    repository.run("add", "--", *edits)
    repository.run("commit", "-m", "notes")
    for name, (_old, new) in edits.items():
        (root / name).write_text(new, encoding="utf-8")
    if staged:
        repository.run("add", "--", *staged)
    owner = FileNotesSessionOwner()
    binding = owner.select_root(root)
    for name in edits:
        assert owner.record_change(binding, SessionChange("modified", name))
    service = FileNotesGitService(
        owner,
        git_executable=repository.git,
        environment=repository.service_environment,
    )
    owner.attach_git_service(service)
    discovery = await service.discover(binding)
    assert discovery.repository is not None
    assert owner.publish_trust(binding, discovery.repository)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        session_owner=owner,
        poll_interval=10,
        autosave_delay=10,
    )
    return owner, service, replica, workspace


async def _open_session_git(workspace, pilot, rows: int) -> None:
    await _wait_until(
        pilot, lambda: workspace.initialized, "scan did not finish", attempts=_GIT_ATTEMPTS
    )
    await _show_manage(workspace, pilot)
    workspace.query_one("#file-notes-session-changes", Button).press()
    await _wait_until(
        pilot,
        lambda: len(workspace._git_panel_widget.rows) == rows,
        "Session Git rows did not arrive",
        attempts=_GIT_ATTEMPTS,
    )
    await _wait_for_current_git_row_projection(workspace)


async def _open_diff(pilot, workspace) -> object:
    from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
        SessionGitDiffDialog,
    )

    view = workspace.query_one("#file-notes-git-view-diff-selected", Button)
    await _wait_until(
        pilot, lambda: view.display and not view.disabled, "View diff not offered"
    )
    view.focus()
    view.press()
    await _wait_until(
        pilot,
        lambda: isinstance(pilot.app.screen, SessionGitDiffDialog),
        "View diff never opened the dialog",
        attempts=_GIT_ATTEMPTS,
    )
    return pilot.app.screen


@pytest.mark.asyncio
async def test_view_diff_reads_a_dash_named_file_and_a_staged_file_from_real_git(
    tmp_path: Path,
) -> None:
    """AC#7, AC#8 and AC#11 at the UI: a ``-``-prefixed note's unstaged diff
    and another note's staged diff, from real git, read-only, with terminal
    controls made visible and markup shown literally. Escape returns focus to
    View diff. RED on dev: NoMatches for the View diff button."""
    from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
        SessionGitDiffDialog,
    )

    owner, service, replica, workspace = await _real_git_workspace(
        tmp_path,
        {
            "-n.md": ("old dash\n", f"new dash {_ESCAPE}[2J [b]markup[/b]\n"),
            "staged.md": ("staged old\n", "staged new\n"),
        },
        staged=("staged.md",),
    )
    try:
        async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
            await _open_session_git(workspace, pilot, rows=2)
            panel = workspace._git_panel_widget
            assert [row.state for row in panel.rows] == ["unstaged", "external_staged"]
            assert panel.selected_group_id == 1
            view = workspace.query_one("#file-notes-git-view-diff-selected", Button)

            dialog = await _open_diff(pilot, workspace)
            # Guard (ADR-097): its rules are off the boot bundle, in the sheet
            # its own CSS_PATH loads on first open; they still apply.
            box = dialog.query_one("#file-notes-git-diff-dialog")
            await _wait_until(
                pilot,
                lambda: (box.outer_size.width, box.region.x) == (110, 5),
                f"the dialog is unstyled: {box.outer_size} at {box.region}",
            )
            title = dialog.query_one("#file-notes-git-diff-title", Static)
            assert _text(title) == "Diff · -n.md"
            text = dialog.query_one("#file-notes-git-diff-text", TextArea)
            assert text.read_only
            assert text.text.startswith("Unstaged changes\n")
            assert "diff --git a/-n.md b/-n.md" in text.text
            assert "-old dash" in text.text
            assert "+new dash \\" + "x1b[2J [b]markup[/b]" in text.text
            assert _ESCAPE not in text.text
            assert "Staged changes" not in text.text and "staged.md" not in text.text
            await pilot.press("escape")
            await _wait_until(
                pilot,
                lambda: not isinstance(pilot.app.screen, SessionGitDiffDialog),
                "Escape did not close the diff",
            )
            await _wait_until(
                pilot, lambda: pilot.app.focused is view, "focus did not return to View diff"
            )

            rows = workspace.query_one("#file-notes-git-rows", ListView)
            rows.focus()
            await pilot.press("down")
            await _wait_until(
                pilot, lambda: panel.selected_group_id == 2, "row 2 not selected"
            )
            dialog = await _open_diff(pilot, workspace)
            assert _text(dialog.query_one("#file-notes-git-diff-title", Static)) == (
                "Diff · staged.md"
            )
            text = dialog.query_one("#file-notes-git-diff-text", TextArea)
            assert text.text.startswith("Staged changes\n")
            assert "-staged old" in text.text and "+staged new" in text.text
            assert "Unstaged changes" not in text.text and "-n.md" not in text.text
            dialog.query_one("#file-notes-git-diff-close", Button).press()
            await _wait_until(
                pilot,
                lambda: not isinstance(pilot.app.screen, SessionGitDiffDialog),
                "Close did not close the diff",
            )
        await workspace.shutdown()
    finally:
        await service.shutdown()
        replica.close()


@pytest.mark.asyncio
async def test_review_commit_shows_the_real_staged_diff_before_confirm(
    tmp_path: Path,
) -> None:
    """AC#7: Review commit discloses, collapsed by default, the staged diff of
    exactly the reviewed notes while Confirm commit is on screen. Real git:
    Stage all, Commit staged, Review commit. RED on dev: NoMatches."""
    owner, service, replica, workspace = await _real_git_workspace(
        tmp_path,
        {
            "-n.md": ("old dash\n", "new dash\n"),
            "two.md": ("two old\n", "two new\n"),
        },
    )
    try:
        async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
            await _open_session_git(workspace, pilot, rows=2)
            panel = workspace._git_panel_widget
            workspace.query_one("#file-notes-git-bulk-toggle", Button).press()
            stage_all = workspace.query_one("#file-notes-git-stage-all", Button)
            await _wait_until(
                pilot, lambda: stage_all.display and not stage_all.disabled, "no Stage all"
            )
            stage_all.press()
            commit = workspace.query_one("#file-notes-git-commit-staged", Button)
            await _wait_until(
                pilot,
                lambda: (
                    [row.state for row in panel.rows] == ["owned", "owned"]
                    and commit.display
                    and not commit.disabled
                ),
                "Stage all did not leave two owned rows and Commit staged (2)",
                attempts=_GIT_ATTEMPTS,
            )
            commit.press()
            await _wait_until(
                pilot, lambda: panel.commit_phase == "form", "commit form did not open"
            )
            await _review_guarded_commit(workspace, pilot, "Reviewed subject")
            diff = workspace.query_one("#file-notes-git-commit-review-diff", TextArea)
            await _wait_until(
                pilot,
                lambda: "+two new" in diff.text,
                f"staged diff never loaded: {diff.text!r}",
                attempts=_GIT_ATTEMPTS,
            )
            assert diff.text.startswith("Staged changes\n")
            assert "-old dash" in diff.text and "+new dash" in diff.text
            assert "-two old" in diff.text
            toggle = workspace.query_one(
                "#file-notes-git-commit-review-diff-toggle", Button
            )
            assert toggle.display and not diff.display
            assert str(toggle.label) == "Show staged diff"
            toggle.press()
            await _wait_until(pilot, lambda: diff.display, "Show staged diff did nothing")
            assert diff.read_only
            assert str(toggle.label) == "Hide staged diff"
            confirm = workspace.query_one("#file-notes-git-commit-confirm", Button)
            assert confirm.display and panel.commit_phase == "review"
            toggle.press()
            await _wait_until(pilot, lambda: not diff.display, "Hide did not collapse")
        await workspace.shutdown()
    finally:
        await service.shutdown()
        replica.close()


def _diff_service(git_service) -> list[tuple[tuple[int, ...], bool]]:
    """Give the suite's fake an immediate ``start_diff`` (presentation only)."""
    from tldw_chatbook.Notes.file_notes_git_diff import SessionGitDiff

    calls: list[tuple[tuple[int, ...], bool]] = []

    async def produce(staged):
        side = "staged" if staged else "worktree"
        return SessionGitDiff(
            staged,
            "ready",
            text=f"diff --git a/two.md b/two.md\n-old {side}\n+new {side}\n",
        )

    def start_diff(binding, group_ids, *, staged):
        calls.append((tuple(group_ids), staged))
        return asyncio.get_running_loop().create_task(produce(staged))

    git_service.start_diff = start_diff
    return calls


def _gated_diff_service(
    git_service, *, fails: bool = False
) -> tuple[list[tuple[int, ...]], list[asyncio.Event]]:
    """A fake ``start_diff`` whose every result waits for its own gate;
    with ``fails`` the read raises once its gate opens."""
    from tldw_chatbook.Notes.file_notes_git_diff import SessionGitDiff

    calls: list[tuple[int, ...]] = []
    gates: list[asyncio.Event] = []

    def start_diff(binding, group_ids, *, staged):
        gate = asyncio.Event()
        calls.append(tuple(group_ids))
        gates.append(gate)

        async def produce():
            await gate.wait()
            if fails:
                raise RuntimeError("the read failed")
            return SessionGitDiff(staged, "ready", text=f"+diff of {tuple(group_ids)}\n")

        return asyncio.get_running_loop().create_task(produce())

    git_service.start_diff = start_diff
    return calls, gates


def _diff_workers(workspace) -> list:
    return [
        worker
        for worker in workspace.app.workers
        if worker.node is workspace and worker.group == "file-notes-git-diff"
    ]


@pytest.mark.parametrize("moved_on", ["back_to_files", "another_row"])
@pytest.mark.asyncio
async def test_a_diff_that_lands_after_the_user_moved_on_opens_nothing(
    tmp_path: Path, moved_on: str
) -> None:
    """The diff loads off the UI path; if the user leaves Session Git or
    selects another row before it lands, no dialog opens over where they
    are now. RED on dev: NoMatches for the View diff button."""
    from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
        SessionGitDiffDialog,
    )

    root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
    calls, gates = _gated_diff_service(git_service)
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(pilot, lambda: len(git_service.status_calls) == 1, "no status")
        await _wait_for_current_git_row_projection(workspace)
        view = workspace.query_one("#file-notes-git-view-diff-selected", Button)
        await _wait_until(
            pilot, lambda: view.display and not view.disabled, "View diff not offered"
        )
        view.press()
        await _wait_until(pilot, lambda: calls == [(1,)], "View diff did not start")
        (worker,) = _diff_workers(workspace)
        if moved_on == "back_to_files":
            workspace.query_one("#file-notes-git-back", Button).press()
            await _wait_until(
                pilot, lambda: workspace._navigator_mode != "git", "Back did nothing"
            )
        else:
            rows = workspace.query_one("#file-notes-git-rows", ListView)
            rows.focus()
            await pilot.press("down")
            await _wait_until(
                pilot,
                lambda: workspace._git_panel_widget.selected_group_id == 2,
                "row 2 not selected",
            )
        gates[0].set()
        await _wait_until(pilot, lambda: worker.is_finished, "the diff never settled")
        await pilot.pause()
        assert not isinstance(pilot.app.screen, SessionGitDiffDialog)
        assert len(pilot.app.screen_stack) == 1
        # Review fix round 1, M1: a dropped result clears its "Loading" line.
        action = workspace.query_one("#file-notes-git-action-status", Static)
        assert "Loading diff" not in _text(action)
    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_a_second_view_diff_supersedes_the_first(tmp_path: Path) -> None:
    """Pressing View diff on another row while the first still loads cancels
    the first presentation; only the second row's diff opens, once. RED on
    dev: NoMatches for the View diff button."""
    from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
        SessionGitDiffDialog,
    )

    root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
    calls, gates = _gated_diff_service(git_service)
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(pilot, lambda: len(git_service.status_calls) == 1, "no status")
        await _wait_for_current_git_row_projection(workspace)
        view = workspace.query_one("#file-notes-git-view-diff-selected", Button)
        await _wait_until(
            pilot, lambda: view.display and not view.disabled, "View diff not offered"
        )
        view.press()
        await _wait_until(pilot, lambda: calls == [(1,)], "first View diff did not start")
        (first,) = _diff_workers(workspace)
        rows = workspace.query_one("#file-notes-git-rows", ListView)
        rows.focus()
        await pilot.press("down")
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.selected_group_id == 2,
            "row 2 not selected",
        )
        view.press()
        await _wait_until(pilot, lambda: calls == [(1,), (2,)], "second did not start")
        await _wait_until(pilot, lambda: first.is_finished, "first was not superseded")
        assert first.state is WorkerState.CANCELLED
        gates[1].set()
        await _wait_until(
            pilot,
            lambda: isinstance(pilot.app.screen, SessionGitDiffDialog),
            "the second diff never opened",
        )
        gates[0].set()
        await pilot.pause()
        dialogs = [s for s in pilot.app.screen_stack if isinstance(s, SessionGitDiffDialog)]
        assert len(dialogs) == 1
        assert _text(dialogs[0].query_one("#file-notes-git-diff-title", Static)) == (
            "Diff · note-2.md"
        )
        assert "+diff of (2,)" in dialogs[0].query_one(
            "#file-notes-git-diff-text", TextArea
        ).text
    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_a_remounted_review_reloads_its_staged_diff(tmp_path: Path) -> None:
    """Pre-flight R4: the retained review re-render (``_rehydrate_commit_
    presentation`` -> ``render_commit_review``, reached by remounting the
    workspace with a ready review) resets the disclosure to "Loading…" and
    must start the load again, or "Loading the staged diff…" sticks. RED on
    dev: NoMatches for the review diff."""
    root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
    calls = _diff_service(git_service)
    app = _RemountWorkspaceHarness(workspace)
    async with app.run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        await _review_guarded_commit(workspace, pilot, "Reviewed subject")
        diff = workspace.query_one("#file-notes-git-commit-review-diff", TextArea)
        await _wait_until(pilot, lambda: "+new staged" in diff.text, "never loaded")
        assert calls == [((1, 2), True)]

        host = app.query_one("#remount-workspace-host")
        await host.remove_children()
        await _wait_until(pilot, lambda: not workspace._active, "did not unmount")
        await host.mount(workspace)
        await _wait_until(
            pilot,
            lambda: workspace._active and workspace._git_panel_widget.commit_phase == "review",
            "the ready review did not re-render after remount",
        )
        remounted = workspace.query_one("#file-notes-git-commit-review-diff", TextArea)
        await _wait_until(
            pilot,
            lambda: len(calls) == 2 and "+new staged" in remounted.text,
            f"the re-rendered review stuck on: {remounted.text!r}",
        )
        assert calls[-1] == ((1, 2), True)
        assert "Loading the staged diff" not in remounted.text
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


# --- Review fix round 1 (TASK-34000.30 N-36, Minors 1-3) ---------------------


async def _open_fake_session_git(workspace, git_service, pilot) -> Button:
    await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
    await _show_manage(workspace, pilot)
    workspace.query_one("#file-notes-session-changes", Button).press()
    await _wait_until(pilot, lambda: len(git_service.status_calls) == 1, "no status")
    await _wait_for_current_git_row_projection(workspace)
    view = workspace.query_one("#file-notes-git-view-diff-selected", Button)
    await _wait_until(
        pilot, lambda: view.display and not view.disabled, "View diff not offered"
    )
    return view


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ready", "fails"])
async def test_view_diff_says_it_is_loading_until_the_dialog_opens(
    tmp_path: Path, outcome: str
) -> None:
    """M1: the press shows "Loading diff for <name>…" at once, beside the
    button; when the dialog opens (with the diff, or with why the read
    failed) the line shows the retained Stage receipt again. RED before the
    fix: the line never said it was loading."""
    from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
        SessionGitDiffDialog,
    )

    root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_git_and_stage_one(workspace, git_service, pilot)
        action = workspace.query_one("#file-notes-git-action-status", Static)
        receipt = _text(action)
        assert action.display and receipt.startswith("Last action:")
        calls, gates = _gated_diff_service(git_service, fails=outcome == "fails")
        view = workspace.query_one("#file-notes-git-view-diff-selected", Button)
        await _wait_until(
            pilot, lambda: view.display and not view.disabled, "View diff not offered"
        )
        view.press()
        await _wait_until(pilot, lambda: calls == [(1,)], "View diff did not start")
        await _wait_until(
            pilot,
            lambda: _text(action) == "Loading diff for note-1.md…",
            f"no loading line: {_text(action)!r}",
        )
        assert action.display
        gates[0].set()
        await _wait_until(
            pilot,
            lambda: isinstance(pilot.app.screen, SessionGitDiffDialog),
            "the dialog never opened",
        )
        text = pilot.app.screen.query_one("#file-notes-git-diff-text", TextArea).text
        if outcome == "fails":
            assert "Git is busy or unavailable. Close, Refresh, then View diff again." in text
        else:
            assert "+diff of (1,)" in text
        assert _text(action) == receipt
    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_view_diff_waits_while_the_index_is_being_updated() -> None:
    """M2: a read started mid-Stage could show a side that no longer exists,
    so View diff is unavailable while the index is updating, as Stage is.
    RED before the fix: View diff stayed enabled."""
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _DiffPanelHarness(panel)
    async with app.run_test(size=(120, 40)) as pilot:
        panel.render_status(_status(_row("unstaged", group_id=3, stage_action="stage")))
        view = panel.query_one("#file-notes-git-view-diff-selected", Button)
        await _wait_until(
            pilot, lambda: view.display and not view.disabled, "View diff not offered"
        )
        panel.set_mutating(True, "Stage in progress…")
        await pilot.pause()
        assert view.display and view.disabled
        panel.set_mutating(False)
        await pilot.pause()
        assert not view.disabled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "after"),
    [("stage", "owned"), ("stage", "unstaged"), ("refresh", "external_staged")],
)
async def test_a_diff_read_across_an_index_change_never_opens_stale(
    tmp_path: Path, change: str, after: str
) -> None:
    """M2: View diff on an unstaged row, then the index changes before the
    read lands. A Stage whose refreshed row now reads staged ("owned") or
    still reads unstaged (the index changed under a status not yet re-read),
    or a Refresh that finds the row staged outside Chatbook: each result is
    dropped with "Diff changed — press View diff again." instead of a dialog
    showing the side as it was. RED before the fix: the stale dialog
    opened."""
    from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
        SessionGitDiffDialog,
    )

    root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
    calls, gates = _gated_diff_service(git_service)
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        view = await _open_fake_session_git(workspace, git_service, pilot)
        view.press()
        await _wait_until(pilot, lambda: calls == [(1,)], "View diff did not start")
        (worker,) = _diff_workers(workspace)
        git_service.rows = (
            _row(
                after,
                group_id=1,
                stage_action="stage" if after == "unstaged" else None,
                unstage_eligible=after == "owned",
                disabled_reason=(
                    "External index state" if after == "external_staged" else None
                ),
            ),
            _row("unstaged", group_id=2, stage_action="stage"),
        )
        if change == "stage":
            workspace.query_one("#file-notes-git-stage-selected", Button).press()
        else:
            workspace.query_one("#file-notes-git-refresh", Button).press()
        await _wait_until(
            pilot,
            lambda: git_service.stage_calls == ([(1,)] if change == "stage" else [])
            and len(git_service.status_calls) == 2,
            f"{change} did not finish and refresh",
        )
        for attribute in ("_git_action_worker", "_git_status_worker"):
            running = getattr(workspace, attribute)
            if running is not None:
                await running.wait()
        await _wait_for_current_git_row_projection(workspace)
        panel = workspace._git_panel_widget
        assert panel.selected_group_id == 1
        assert [row.state for row in panel.rows][0] == after
        gates[0].set()
        await _wait_until(pilot, lambda: worker.is_finished, "the diff never settled")
        await pilot.pause()
        assert not isinstance(pilot.app.screen, SessionGitDiffDialog)
        action = workspace.query_one("#file-notes-git-action-status", Static)
        assert _text(action) == "Diff changed — press View diff again."
    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_a_review_diff_that_cannot_start_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3: when the staged-diff load cannot start (here the owner's Git
    service is gone by the time the review lands), the disclosure says so
    instead of "Loading the staged diff…" forever. RED before the fix."""
    from textual.widgets import Input

    root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        git_service.review_release = asyncio.Event()
        workspace.query_one("#file-notes-git-commit-subject", Input).value = "Subject"
        await pilot.pause()
        workspace.query_one("#file-notes-git-commit-review", Button).press()
        await _wait_until(
            pilot, lambda: len(git_service.review_calls) == 1, "review did not start"
        )
        monkeypatch.setattr(workspace, "_session_git_service", lambda: None)
        git_service.review_release.set()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "review",
            "the review did not land",
        )
        diff = workspace.query_one("#file-notes-git-commit-review-diff", TextArea)
        await _wait_until(
            pilot, lambda: "Loading" not in diff.text, f"stuck on: {diff.text!r}"
        )
        assert diff.text == (
            "The staged diff isn't available right now. "
            "Cancel commit, Refresh, then review again."
        )
        monkeypatch.undo()
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_a_view_diff_queued_behind_an_admitted_stage_reads_nothing(
    tmp_path: Path,
) -> None:
    """Review M6 (parked from the N-36 UI review): View diff is disabled while
    the index updates, but two presses inside one frame queue its request
    behind Stage's, so the handler runs after Stage was admitted -- and a
    read there can land before the post-Stage refresh. The handler refuses
    while the session mutation is active. RED before: the read started."""
    from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
        SessionGitDiffDialog,
    )

    root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
    calls = _diff_service(git_service)
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        view = await _open_fake_session_git(workspace, git_service, pilot)
        git_service.action_release = asyncio.Event()
        stage = workspace.query_one("#file-notes-git-stage-selected", Button)
        # Both presses in one frame: neither handler has run yet.
        stage.press()
        view.press()
        await _wait_until(
            pilot, lambda: owner.mutation_active(binding), "Stage was not admitted"
        )
        for _ in range(4):
            await pilot.pause()
        assert git_service.stage_calls == [(1,)]
        assert calls == [], "a diff read started while the index was updating"
        assert not _diff_workers(workspace)
        assert not isinstance(pilot.app.screen, SessionGitDiffDialog)
        action = workspace.query_one("#file-notes-git-action-status", Static)
        assert "Loading diff" not in _text(action)
        git_service.action_release.set()
        await _wait_until(
            pilot,
            lambda: not owner.mutation_active(binding),
            "the Stage never settled",
        )
    await workspace.shutdown()
    replica.close()
