"""Mounted behavior tests for the File Notes Session Git navigator."""

from __future__ import annotations

import asyncio
import os
import re
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from rich.cells import cell_len
from textual.app import ComposeResult

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from textual.color import Color
from textual.containers import Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import (
    Button,
    Collapsible,
    Input,
    Label,
    ListView,
    Static,
    TextArea,
    Tree,
)

sys.modules.setdefault("parakeet_mlx", types.ModuleType("parakeet_mlx"))

from tldw_chatbook.Notes.file_notes_git_service import (  # noqa: E402
    DiscoveryResult,
    FileNotesGitService,
    GitActionResult,
    GitCommandResult,
    GitMutationAdmissionError,
    RetainedCommitOperation,
    coalesce_session_changes,
)
from tldw_chatbook.Notes.file_notes_git_commit import (  # noqa: E402
    CommitIncludedNote,
    CommitOutcome,
    CommitRecoveryProjection,
    CommitReviewHandle,
    CommitReviewProjection,
    CommitReviewResult,
    GitIdentity,
)
from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica  # noqa: E402
from tldw_chatbook.Notes.file_notes_session_owner import (  # noqa: E402
    FileSystemIdentity,
    FileNotesSessionOwner,
    HeadIdentity,
    RepositoryIdentity,
    SequencedSessionChange,
    SessionBinding,
    SessionChange,
    SessionChangeAction,
    SessionChangeGroup,
    SessionGitRow,
    SessionGitRowState,
    SessionGitStageAction,
    SessionGitStatus,
)
from tldw_chatbook.css.Themes.themes import ALL_THEMES  # noqa: E402
from tldw_chatbook.Widgets.Library.library_file_notes_git_panel import (  # noqa: E402
    LibraryFileNotesGitPanel,
    SessionGitTrustDialog,
    _middle_elide_cells,
)
from tldw_chatbook.Widgets.Library import (  # noqa: E402
    library_file_notes_git_panel as git_panel_module,
)
from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (  # noqa: E402
    LibraryFileNotesWorkspace,
)


_ASYNC_POLL_ATTEMPTS = 200
_ASYNC_POLL_INTERVAL_SECONDS = 0.01


def test_action_layout_tolerates_rows_not_yet_mounted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mount/teardown race must not query action rows before they exist."""
    panel = LibraryFileNotesGitPanel()
    monkeypatch.setattr(
        LibraryFileNotesGitPanel,
        "is_mounted",
        property(lambda _panel: True),
    )

    panel._sync_action_layout(80)


class _PanelHarness(ConsolidatedCSSApp):
    """Mount one panel and record its typed presentation messages."""

    CSS_PATH = BUNDLED_STYLESHEET

    def __init__(self, panel: LibraryFileNotesGitPanel) -> None:
        super().__init__()
        self.panel = panel
        self.messages: list[object] = []

    def compose(self) -> ComposeResult:
        yield self.panel

    def on_library_file_notes_git_panel_back_requested(
        self,
        message: LibraryFileNotesGitPanel.BackRequested,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_refresh_requested(
        self,
        message: LibraryFileNotesGitPanel.RefreshRequested,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_trust_requested(
        self,
        message: LibraryFileNotesGitPanel.TrustRequested,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_stage_requested(
        self,
        message: LibraryFileNotesGitPanel.StageRequested,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_unstage_requested(
        self,
        message: LibraryFileNotesGitPanel.UnstageRequested,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_commit_staged_requested(
        self,
        message,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_commit_draft_changed(
        self,
        message,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_review_commit_requested(
        self,
        message,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_edit_commit_message_requested(
        self,
        message,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_cancel_commit_requested(
        self,
        message,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_confirm_commit_requested(
        self,
        message,
    ) -> None:
        self.messages.append(message)

    def on_library_file_notes_git_panel_check_commit_again_requested(
        self,
        message,
    ) -> None:
        self.messages.append(message)


class _ThemedPanelHarness(_PanelHarness):
    """Mount the panel with the production design-system bundle and themes."""

    CSS_PATH = str(
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook"
        / "css"
        / "tldw_cli_modular.tcss"
    )

    def on_mount(self) -> None:
        for theme in ALL_THEMES:
            self.register_theme(theme)


class _PanelWithOutsideControlHarness(_PanelHarness):
    """Mount one unrelated focus target beside the panel."""

    def compose(self) -> ComposeResult:
        yield Button("Outside panel", id="outside-panel-control")
        yield self.panel


class _DialogHarness(ConsolidatedCSSApp):
    """Open a Session Git trust dialog at mount."""

    CSS_PATH = BUNDLED_STYLESHEET

    def __init__(self, dialog: SessionGitTrustDialog) -> None:
        super().__init__()
        self.dialog = dialog
        self.result: bool | None = None

    def on_mount(self) -> None:
        self.push_screen(self.dialog, callback=self._remember)

    def _remember(self, result: bool | None) -> None:
        self.result = result


class _WorkspaceHarness(ConsolidatedCSSApp):
    """Mount one real File Notes workspace."""

    CSS_PATH = BUNDLED_STYLESHEET

    def __init__(self, workspace: LibraryFileNotesWorkspace) -> None:
        super().__init__()
        self.workspace = workspace

    def compose(self) -> ComposeResult:
        yield self.workspace


class _RemountWorkspaceHarness(ConsolidatedCSSApp):
    """Mount one retained workspace beneath a removable host."""

    CSS_PATH = BUNDLED_STYLESHEET

    def __init__(self, workspace: LibraryFileNotesWorkspace) -> None:
        super().__init__()
        self.workspace = workspace

    def compose(self) -> ComposeResult:
        with Vertical(id="remount-workspace-host"):
            yield self.workspace


class _FakeGitService:
    """Real-signature retained-task fake for the workspace presentation seam."""

    def __init__(
        self,
        owner: FileNotesSessionOwner,
        rows: tuple[SessionGitRow, ...],
    ) -> None:
        self.owner = owner
        self.repository = _repository()
        self.head = HeadIdentity.attached("feature/session-git", "a" * 40)
        self.rows = rows
        self.discovery_calls: list[SessionBinding] = []
        self.revalidate_calls: list[tuple[SessionBinding, RepositoryIdentity]] = []
        self.status_calls: list[tuple[SequencedSessionChange, ...]] = []
        self.stage_calls: list[tuple[int, ...]] = []
        self.unstage_calls: list[tuple[int, ...]] = []
        self.revalidate_result = True
        self.discovery_result: DiscoveryResult | None = None
        self.status_release: asyncio.Event | None = None
        self.status_error: Exception | None = None
        self.action_release: asyncio.Event | None = None
        self.action_error: Exception | None = None
        self.review_release: asyncio.Event | None = None
        self.confirmation_release: asyncio.Event | None = None
        self.commit_release: asyncio.Event | None = None
        self.cancel_cleanup_release: asyncio.Event | None = None
        self.commit_started = asyncio.Event()
        self.review_calls: list[tuple[SessionBinding, str, str]] = []
        self.commit_calls: list[
            tuple[SessionBinding, CommitReviewHandle, str | None, str]
        ] = []
        self.recovery_calls: list[SessionBinding] = []
        self.review_results: list[CommitReviewResult] = []
        self.commit_outcomes: list[CommitOutcome] = []
        self.recovery_outcomes: list[CommitOutcome] = []
        self.published_commit_status: SessionGitStatus | None = None
        self._status_binding: SessionBinding | None = None
        self._status_task: asyncio.Task[SessionGitStatus] | None = None
        self._commit_operation: RetainedCommitOperation | None = None
        self._commit_cycle: asyncio.Task[CommitReviewResult | CommitOutcome] | None = (
            None
        )
        self._commit_child_started = False

    async def discover(self, binding: SessionBinding) -> DiscoveryResult:
        self.discovery_calls.append(binding)
        return self.discovery_result or DiscoveryResult(
            "ready",
            repository=self.repository,
            head=self.head,
        )

    async def revalidate_repository(
        self,
        binding: SessionBinding,
        repository: RepositoryIdentity,
    ) -> bool:
        self.revalidate_calls.append((binding, repository))
        return self.revalidate_result

    def retained_status(
        self,
        binding: SessionBinding,
    ) -> asyncio.Task[SessionGitStatus] | None:
        """Expose active service work without starting or transferring it."""
        task = self._status_task
        if binding != self._status_binding or task is None or task.done():
            return None
        return task

    def start_status(
        self,
        binding: SessionBinding,
        changes: tuple[SequencedSessionChange, ...],
    ) -> asyncio.Task[SessionGitStatus]:
        self.status_calls.append(tuple(changes))
        release = self.status_release
        error = self.status_error
        repository = self.repository
        head = self.head
        rows = self.rows

        async def finish() -> SessionGitStatus:
            if release is not None:
                await release.wait()
            if error is not None:
                raise error
            generation = self.owner.next_status_generation(binding)
            assert generation is not None
            status = SessionGitStatus(
                binding_generation=binding.generation,
                status_generation=generation,
                state="ready",
                rows=rows,
                repository=repository,
                head=head,
            )
            self.owner.publish_status(binding, status)
            return status

        task = asyncio.create_task(finish())
        self._status_binding = binding
        self._status_task = task
        return task

    def start_stage(
        self,
        binding: SessionBinding,
        group_ids: tuple[int, ...],
    ) -> asyncio.Task[GitActionResult]:
        return self._start_action("stage", binding, group_ids)

    def start_unstage(
        self,
        binding: SessionBinding,
        group_ids: tuple[int, ...],
    ) -> asyncio.Task[GitActionResult]:
        return self._start_action("unstage", binding, group_ids)

    def _start_action(
        self,
        action: str,
        binding: SessionBinding,
        group_ids: tuple[int, ...],
    ) -> asyncio.Task[GitActionResult]:
        admission = self.owner.admit_mutation(binding)
        if admission.lease is None:
            raise GitMutationAdmissionError(
                admission.reason or "mutation_active",
                "mutation refused",
            )
        requested = tuple(group_ids)
        if action == "stage":
            self.stage_calls.append(requested)
        else:
            self.unstage_calls.append(requested)
        error = self.action_error

        async def finish() -> GitActionResult:
            try:
                if self.action_release is not None:
                    await self.action_release.wait()
                if error is not None:
                    raise error
                self.owner.clear_status(binding)
                return GitActionResult(
                    action,  # type: ignore[arg-type]
                    "success",
                    requested,
                    staged_group_ids=requested if action == "stage" else (),
                    unstaged_group_ids=requested if action == "unstage" else (),
                )
            finally:
                assert admission.lease is not None
                admission.lease.release()

        return asyncio.create_task(finish())

    def retained_commit_operation(
        self,
        binding: SessionBinding,
    ) -> RetainedCommitOperation | None:
        operation = self._commit_operation
        if operation is None or operation.binding != binding:
            return None
        return operation

    def start_commit_review(
        self,
        binding: SessionBinding,
        subject: str,
        body: str = "",
    ) -> asyncio.Task[CommitReviewResult]:
        self.review_calls.append((binding, subject, body))
        admission = self.owner.admit_mutation(binding)
        if admission.lease is None:
            raise GitMutationAdmissionError(
                admission.reason or "mutation_active",
                "commit review refused",
            )
        release = self.review_release
        handle = CommitReviewHandle(object())
        groups = coalesce_session_changes(self.owner.snapshot(binding).changes)
        notes = tuple(
            CommitIncludedNote(
                group.group_id,
                (
                    group.current_path
                    if group.destination_path is None
                    else f"{group.source_path} -> {group.destination_path}"
                ),
                "Modified",
            )
            for group in groups
        )
        projection = CommitReviewProjection(
            branch="refs/heads/feature/session-git",
            old_commit="a" * 40,
            message=f"{subject.strip()}\n"
            + (f"\n{body.strip()}\n" if body.strip() else ""),
            included_notes=notes,
            author=GitIdentity("Author", "author@example.test"),
            committer=GitIdentity("Committer", "committer@example.test"),
        )

        async def finish() -> CommitReviewResult:
            try:
                if release is not None:
                    await release.wait()
                if self.review_results:
                    return self.review_results.pop(0)
                return CommitReviewResult("ready", handle, projection)
            except asyncio.CancelledError:
                if self.cancel_cleanup_release is not None:
                    await self.cancel_cleanup_release.wait()
                return CommitReviewResult(
                    "cancelled",
                    message="Commit review was cancelled.",
                )
            finally:
                assert admission.lease is not None
                admission.lease.release()

        cycle = asyncio.create_task(finish())
        self._commit_cycle = cycle
        self._commit_operation = RetainedCommitOperation(
            binding,
            "review",
            cycle,
        )

        async def shielded() -> CommitReviewResult:
            result = await asyncio.shield(cycle)
            assert isinstance(result, CommitReviewResult)
            return result

        return asyncio.create_task(shielded())

    def start_commit(
        self,
        binding: SessionBinding,
        handle: CommitReviewHandle,
        *,
        subject: str | None = None,
        body: str = "",
    ) -> asyncio.Task[CommitOutcome]:
        self.commit_calls.append((binding, handle, subject, body))
        admission = self.owner.admit_mutation(binding)
        if admission.lease is None:
            raise GitMutationAdmissionError(
                admission.reason or "mutation_active",
                "commit refused",
            )
        confirmation_release = self.confirmation_release
        commit_release = self.commit_release
        child_signal = asyncio.get_running_loop().create_future()
        outcome = (
            self.commit_outcomes.pop(0)
            if self.commit_outcomes
            else CommitOutcome(
                "failed_unchanged",
                "Git did not create a commit; state is unchanged.",
            )
        )
        self._commit_child_started = False

        async def finish() -> CommitOutcome:
            result = outcome
            try:
                if confirmation_release is not None:
                    await confirmation_release.wait()
                self._commit_child_started = True
                child_signal.set_result(True)
                self.commit_started.set()
                if commit_release is not None:
                    await commit_release.wait()
            except asyncio.CancelledError:
                if self.cancel_cleanup_release is not None:
                    await self.cancel_cleanup_release.wait()
                result = CommitOutcome(
                    "cancelled",
                    "Commit confirmation was cancelled.",
                )
            finally:
                if not child_signal.done():
                    child_signal.set_result(False)
                assert admission.lease is not None
                admission.lease.release()
            if result.state == "succeeded" and self.published_commit_status is not None:
                assert self.owner.publish_status(
                    binding,
                    self.published_commit_status,
                )
            return result

        cycle = asyncio.create_task(finish())
        self._commit_cycle = cycle
        self._commit_operation = RetainedCommitOperation(
            binding,
            "commit",
            cycle,
            child_signal,
        )

        async def shielded() -> CommitOutcome:
            result = await asyncio.shield(cycle)
            assert isinstance(result, CommitOutcome)
            return result

        return asyncio.create_task(shielded())

    def cancel_commit(
        self,
        binding: SessionBinding,
    ) -> bool:
        operation = self._commit_operation
        cycle = self._commit_cycle
        if operation is None or cycle is None or operation.binding != binding:
            return False
        if cycle.done():
            if operation.kind == "review":
                self._commit_operation = None
                return True
            return False
        if operation.kind == "commit" and self._commit_child_started:
            return False
        cycle.cancel()
        return True

    def check_commit_again(
        self,
        binding: SessionBinding,
    ) -> asyncio.Task[CommitOutcome]:
        self.recovery_calls.append(binding)
        outcome = (
            self.recovery_outcomes.pop(0)
            if self.recovery_outcomes
            else CommitOutcome(
                "uncertain",
                "Commit outcome remains uncertain.",
            )
        )

        async def finish() -> CommitOutcome:
            await asyncio.sleep(0)
            return outcome

        cycle = asyncio.create_task(finish())
        self._commit_cycle = cycle
        self._commit_operation = RetainedCommitOperation(
            binding,
            "recovery",
            cycle,
        )
        return cycle

    def shutdown(self) -> None:
        return


class _PathspecRecordingRunner:
    """Serve deterministic Git reads and retain real service command argv."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls: list[tuple[str | bytes, ...]] = []

    async def run(
        self,
        argv: Sequence[str | bytes],
        *,
        cwd: str,
        environment: Mapping[str, str],
        stdin: bytes | None = None,
        timeout: float | None = None,
    ) -> GitCommandResult:
        del cwd, environment, stdin, timeout
        command = tuple(argv)
        self.calls.append(command)
        text = tuple(os.fsdecode(argument) for argument in command)
        if "--is-inside-work-tree" in text:
            return GitCommandResult(0, b"true\n", b"")
        if "--show-toplevel" in text:
            return GitCommandResult(0, os.fsencode(self.root) + b"\n", b"")
        if "--absolute-git-dir" in text or "--git-common-dir" in text:
            return GitCommandResult(
                0,
                os.fsencode(self.root / ".git") + b"\n",
                b"",
            )
        if "symbolic-ref" in text:
            return GitCommandResult(0, b"refs/heads/main\n", b"")
        if "rev-parse" in text:
            return GitCommandResult(0, (b"a" * 40) + b"\n", b"")
        if "config" in text:
            return GitCommandResult(1, b"", b"")
        if "ls-files" in text:
            return GitCommandResult(0, b"", b"")
        if "status" in text:
            boundary = command.index("--")
            payload = b"".join(
                b"? " + os.fsencode(path) + b"\0" for path in command[boundary + 1 :]
            )
            return GitCommandResult(0, payload, b"")
        raise AssertionError(f"Unexpected Git command: {text!r}")

    def shutdown(self) -> None:
        return


def _repository(
    worktree_root: str = "/canonical/repository",
    *,
    identity: FileSystemIdentity | None = None,
) -> RepositoryIdentity:
    identity = identity or FileSystemIdentity(1, 2)
    return RepositoryIdentity(
        worktree_root=worktree_root,
        git_dir=f"{worktree_root}/.git",
        git_common_dir=f"{worktree_root}/.git",
        worktree_identity=identity,
        git_dir_identity=identity,
        git_common_dir_identity=identity,
    )


def _row(
    state: SessionGitRowState,
    *,
    group_id: int = 1,
    stage_action: SessionGitStageAction | None = None,
    unstage_eligible: bool = False,
    disabled_reason: str | None = None,
    latest_action: SessionChangeAction = "modified",
    source_path: str | None = None,
    destination_path: str | None = None,
) -> SessionGitRow:
    source = source_path or f"note-{group_id}.md"
    current = destination_path or source
    return SessionGitRow(
        SessionChangeGroup(
            group_id=group_id,
            endpoints=(
                (source,) if destination_path is None else (source, destination_path)
            ),
            source_path=source,
            destination_path=destination_path,
            current_path=current,
            latest_action=latest_action,
            latest_sequence=group_id,
            move_edges=(
                () if destination_path is None else ((source, destination_path),)
            ),
        ),
        state,
        stage_action=stage_action,
        unstage_eligible=unstage_eligible,
        disabled_reason=disabled_reason,
    )


def _status(
    *rows: SessionGitRow,
    state: str = "ready",
    message: str | None = None,
) -> SessionGitStatus:
    return SessionGitStatus(
        binding_generation=1,
        status_generation=1,
        state=state,  # type: ignore[arg-type]
        rows=rows,
        repository=_repository(),
        head=HeadIdentity.attached("feature/session-git", "a" * 40),
        message=message,
    )


def _panel_projection_type(name: str) -> type:
    projection_type = getattr(git_panel_module, name, None)
    assert isinstance(projection_type, type), f"{name} is not implemented"
    return projection_type


def _commit_draft_projection(
    *,
    binding_key: object | None = None,
    branch: str = "refs/heads/feature/session-git",
    staged_note_count: int = 2,
    subject: str = "",
    body: str = "",
    subject_error: str | None = None,
    body_error: str | None = None,
) -> object:
    projection_type = _panel_projection_type("CommitDraftProjection")
    return projection_type(
        binding_key=binding_key if binding_key is not None else object(),
        branch=branch,
        staged_note_count=staged_note_count,
        subject=subject,
        body=body,
        subject_error=subject_error,
        body_error=body_error,
    )


def _commit_review_projection(
    *,
    message: str = "Summarize [review]\n\nKeep exact body.\n",
    paths: tuple[tuple[str, str], ...] = (
        ("Modified", "folder/[literal]-one.md"),
        ("Moved", "old/place.md → new/place.md"),
    ),
) -> object:
    notes = tuple(
        CommitIncludedNote(
            group_id=index,
            display_text=path,
            change_type=change_type,
        )
        for index, (change_type, path) in enumerate(paths, 1)
    )
    review = CommitReviewProjection(
        branch="refs/heads/feature/[literal]",
        old_commit="a" * 40,
        message=message,
        included_notes=notes,
        author=GitIdentity("[Author]", "author@example.test"),
        committer=GitIdentity("[Committer]", "committer@example.test"),
    )
    note_type = _panel_projection_type("CommitReviewNoteProjection")
    projection_type = _panel_projection_type("CommitPanelReviewProjection")
    return projection_type(
        review=review,
        repository=_repository(),
        included_notes=tuple(
            note_type(note=note)
            for note, (_change_type, _path) in zip(
                notes,
                paths,
                strict=True,
            )
        ),
    )


def _commit_result_projection(
    outcome: CommitOutcome,
    *,
    can_check_again: bool | None = None,
) -> object:
    projection_type = _panel_projection_type("CommitResultProjection")
    recovery = (
        None
        if can_check_again is None
        else CommitRecoveryProjection(outcome.message, can_check_again)
    )
    return projection_type(outcome=outcome, recovery=recovery)


def _workspace_fixture(
    tmp_path: Path,
    *,
    trusted: bool = True,
) -> tuple[
    Path,
    FileNotesSessionOwner,
    SessionBinding,
    FileNotesReplica,
    _FakeGitService,
    LibraryFileNotesWorkspace,
]:
    root = tmp_path / "notes"
    (root / "folder").mkdir(parents=True)
    (root / "folder" / "one.md").write_text("needle one", encoding="utf-8")
    (root / "two.md").write_text("needle two", encoding="utf-8")
    owner = FileNotesSessionOwner()
    binding = owner.select_root(root)
    assert owner.record_change(binding, SessionChange("modified", "folder/one.md"))
    assert owner.record_change(binding, SessionChange("modified", "two.md"))
    rows = (
        _row("unstaged", group_id=1, stage_action="stage"),
        _row("unstaged", group_id=2, stage_action="stage"),
    )
    git_service = _FakeGitService(owner, rows)
    owner.attach_git_service(git_service)
    if trusted:
        assert owner.publish_trust(binding, git_service.repository)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        session_owner=owner,
        poll_interval=10,
        autosave_delay=10,
    )
    return root, owner, binding, replica, git_service, workspace


def _text(widget: Static | Label) -> str:
    renderable = widget.renderable
    return getattr(renderable, "plain", str(renderable))


def _flat_text(widget: Static | Label) -> str:
    """Flatten intentional two-line fitting without changing word spacing."""
    return " ".join(_text(widget).split())


def _is_effectively_displayed(widget: Widget) -> bool:
    """Return whether the widget and every mounted ancestor are displayed."""
    current: Widget | None = widget
    while current is not None:
        if current.display is False or current.styles.display == "none":
            return False
        current = current.parent
    return True


def _rendered_text(widget: Static) -> str:
    """Return only the strips that are actually visible inside one Static."""
    return "\n".join(
        widget.render_line(y).text.rstrip() for y in range(widget.content_region.height)
    ).rstrip()


def _assert_git_mutations_disabled(
    workspace: LibraryFileNotesWorkspace,
) -> None:
    for selector in (
        "#file-notes-git-stage-selected",
        "#file-notes-git-stage-all",
    ):
        assert workspace.query_one(selector, Button).disabled


async def _wait_until(
    pilot,
    predicate: Callable[[], bool],
    message: str,
    *,
    attempts: int = 80,
) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError(message)


async def _show_manage(
    workspace: LibraryFileNotesWorkspace,
    pilot,
) -> None:
    """Enter the retained Manage surface that owns Session Git."""
    if workspace.work_mode == "manage":
        return
    workspace.query_one("#file-notes-manage", Button).press()
    await _wait_until(
        pilot,
        lambda: workspace.work_mode == "manage",
        "Manage mode did not open",
    )


async def _wait_for_current_git_row_projection(
    workspace: LibraryFileNotesWorkspace,
) -> None:
    """Wait until the panel model and mounted row projection agree."""
    panel = workspace._git_panel_widget
    row_list = panel.query_one("#file-notes-git-rows", ListView)
    for _ in range(_ASYNC_POLL_ATTEMPTS):
        mounted_count = len(panel.query(".file-notes-git-row"))
        if mounted_count == len(panel.rows) and row_list.display is bool(panel.rows):
            return
        await asyncio.sleep(_ASYNC_POLL_INTERVAL_SECONDS)
    raise AssertionError(
        "Git row projection did not settle: "
        f"model={len(panel.rows)}, mounted={mounted_count}, "
        f"display={row_list.display}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((120, 40), (40, 20)))
async def test_git_focus_surfaces_follow_the_active_theme_tokens(
    size: tuple[int, int],
) -> None:
    css = LibraryFileNotesGitPanel.DEFAULT_CSS
    assert re.search(r"^\s*\$ds-focus-(?:bg|fg)\s*:", css, re.MULTILINE) is None

    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _ThemedPanelHarness(panel)
    observed: dict[str, Color] = {}

    async with app.run_test(size=size) as pilot:
        panel.render_status(_status(_row("unstaged", stage_action="stage")))
        await _wait_until(
            pilot,
            lambda: len(panel.query(".file-notes-git-row")) == 1,
            "Git row did not mount",
        )
        row_list = panel.query_one("#file-notes-git-rows", ListView)
        back = panel.query_one("#file-notes-git-back", Button)
        commit_workflow = panel.query_one("#file-notes-git-commit-workflow")
        commit_body = panel.query_one("#file-notes-git-commit-body")

        for theme_name in ("textual-dark", "agentic_terminal"):
            app.theme = theme_name
            expected_focus = Color.parse(
                str(app.get_css_variables()["primary-background"])
            )
            expected_outline = Color.parse(str(app.get_css_variables()["primary"]))
            panel.query_one("#file-notes-git-list-surface").display = True
            commit_workflow.display = False
            row_list.index = 0
            row_list.focus()
            await pilot.pause()
            await pilot.pause()

            row = panel.query_one(".file-notes-git-row")
            assert row.has_class("-highlight")
            assert row.styles.text_style.bold
            assert row.styles.text_style.underline
            assert row.region.height == 2
            observed[theme_name] = row.styles.background
            assert observed[theme_name] == expected_focus

            back.focus()
            await pilot.pause()
            assert back.has_focus
            assert back.render_line(0).text.strip() == str(back.label)
            assert back.styles.background == observed[theme_name]

            panel.query_one("#file-notes-git-list-surface").display = False
            commit_workflow.display = True
            commit_body.focus()
            await pilot.pause()
            assert commit_body.has_focus
            assert commit_body.styles.outline.top[1] == expected_outline

        assert observed["textual-dark"] != observed["agentic_terminal"]


async def _open_git_and_stage_one(
    workspace: LibraryFileNotesWorkspace,
    git_service: _FakeGitService,
    pilot,
) -> None:
    """Reach one proven mounted Stage result for lifetime regressions."""
    await _show_manage(workspace, pilot)
    workspace.query_one("#file-notes-session-changes", Button).press()
    await _wait_until(
        pilot,
        lambda: (
            len(git_service.status_calls) == 1
            and len(workspace._git_panel_widget.rows) == 2
        ),
        "initial status did not finish",
    )
    await _wait_for_current_git_row_projection(workspace)
    workspace.query_one("#file-notes-git-stage-selected", Button).press()
    for _ in range(_ASYNC_POLL_ATTEMPTS):
        if (
            len(git_service.status_calls) == 2
            and workspace.query_one(
                "#file-notes-git-action-status",
                Static,
            ).display
        ):
            break
        await asyncio.sleep(_ASYNC_POLL_INTERVAL_SECONDS)
    else:
        raise AssertionError("Stage result did not render")
    action_worker = workspace._git_action_worker
    if action_worker is not None:
        await action_worker.wait()
    status_worker = workspace._git_status_worker
    if status_worker is not None:
        await status_worker.wait()
    await _wait_for_current_git_row_projection(workspace)


async def _open_guarded_commit_form(
    workspace: LibraryFileNotesWorkspace,
    git_service: _FakeGitService,
    pilot,
    *,
    focus_commit_entry: bool = False,
) -> None:
    """Open Prepare mode and enter the binding-scoped commit form."""
    git_service.rows = (
        _row("owned", group_id=1, unstage_eligible=True),
        _row("owned", group_id=2, unstage_eligible=True),
    )
    await _show_manage(workspace, pilot)
    workspace.query_one("#file-notes-session-changes", Button).press()
    await _wait_until(
        pilot,
        lambda: (
            len(git_service.status_calls) == 1
            and workspace.query_one(
                "#file-notes-git-commit-staged",
                Button,
            ).display
        ),
        "guarded commit availability did not render",
    )
    await _wait_for_current_git_row_projection(workspace)
    commit = workspace.query_one(
        "#file-notes-git-commit-staged",
        Button,
    )
    assert str(commit.label) == "Commit staged (2)"
    if focus_commit_entry:
        commit.focus()
        await _wait_until(
            pilot,
            lambda: commit.has_focus,
            "guarded commit entry did not receive focus",
        )
    commit.press()
    # The panel shows the form before the workspace adopts the draft from its
    # CommitStagedRequested message; callers read the key next (TASK-38693).
    await _wait_until(
        pilot,
        lambda: (
            workspace._git_panel_widget.commit_phase == "form"
            and workspace._active_commit_key() is not None
        ),
        "guarded commit form did not open",
    )


async def _review_guarded_commit(
    workspace: LibraryFileNotesWorkspace,
    pilot,
    subject: str,
) -> None:
    """Move an open guarded draft through retained review."""
    workspace.query_one(
        "#file-notes-git-commit-subject",
        Input,
    ).value = subject
    await pilot.pause()
    workspace.query_one(
        "#file-notes-git-commit-review",
        Button,
    ).press()
    await _wait_until(
        pilot,
        lambda: workspace._git_panel_widget.commit_phase == "review",
        "guarded commit review did not render",
    )


async def _assert_visible_editor_actions_fit(
    workspace: LibraryFileNotesWorkspace,
    pilot,
) -> None:
    """Assert each disclosed action is complete when scrolled into its pane."""
    pane = workspace.query_one("#file-notes-editor-pane")
    visible_actions = tuple(
        button for button in pane.query(Button) if _is_effectively_displayed(button)
    )
    assert visible_actions
    clipped_labels: dict[str | None, tuple[str, str]] = {}
    for button in visible_actions:
        button.scroll_visible(animate=False)
        await pilot.pause()
        label = str(button.label)
        rendered_label = button.render_line(0).text.strip()
        if rendered_label != label:
            clipped_labels[button.id] = (label, rendered_label)
        assert button.render().plain == label
        assert cell_len(label) <= button.content_region.width
        assert button.region.x >= pane.region.x
        assert button.region.right <= pane.region.right
        assert button.region.y >= pane.region.y
        assert button.region.bottom <= pane.region.bottom
    assert not clipped_labels, f"clipped editor action labels: {clipped_labels}"


async def _assert_visible_panel_buttons_fit(
    panel,
    pilot,
    *,
    allow_compact_label_clip: bool = False,
) -> None:
    bounds = panel.content_region
    # task-15790 (sweep inventory): this helper pinned the retired fixed
    # `$ds-focus-bg` literal (#51677e). task-15509 (77998601b) made focus
    # surfaces follow the ACTIVE THEME -- background from the theme's
    # `primary-background` variable -- and its own test asserts the fixed
    # token is gone from the panel CSS. Assert the semantic contract the
    # way that test does, so these ten cases stop re-pinning a retired
    # constant and start guarding the theming they actually run under.
    expected_focus = Color.parse(
        str(panel.app.get_css_variables()["primary-background"])
    )
    for button in panel.query(Button):
        if not _is_effectively_displayed(button):
            continue
        button.focus()
        await pilot.pause()
        assert button.has_focus
        label = str(button.label)
        assert button.render().plain == label
        if not allow_compact_label_clip:
            assert cell_len(label) <= button.content_region.width
        assert button.region.x >= bounds.x
        assert button.region.right <= bounds.right
        assert button.region.y >= bounds.y
        assert button.region.bottom <= bounds.bottom
        assert not button.styles.outline
        assert button.styles.background == expected_focus
        assert button.styles.text_style.bold
        assert button.styles.text_style.underline


@pytest.mark.asyncio
async def test_commit_panel_count_uses_only_the_authorized_projection() -> None:
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_status(
            _status(
                _row("owned", group_id=1, unstage_eligible=True),
                _row("owned", group_id=2, unstage_eligible=True),
                _row("owned", group_id=3, unstage_eligible=True),
            )
        )
        projected = _commit_draft_projection(staged_note_count=2)
        panel.render_commit_availability(projected)
        await pilot.pause()

        commit_button = panel.query_one(
            "#file-notes-git-commit-staged",
            Button,
        )
        zero_copy = panel.query_one("#file-notes-git-commit-zero", Static)
        assert str(commit_button.label) == "Commit staged (2)"
        assert not commit_button.disabled
        assert not zero_copy.display
        with pytest.raises(FrozenInstanceError):
            setattr(projected, "staged_note_count", 3)

        panel.render_commit_availability(_commit_draft_projection(staged_note_count=0))
        await pilot.pause()
        # task-15790: the Library a11y batch's disabled-presentation
        # convention prefixes a "○ " marker onto disabled actions
        # (`_sync_disabled_action_presentation`); at zero staged notes the
        # commit action is disabled (and hidden -- asserted below), so the
        # label carries the marker.
        assert str(commit_button.label) == "○ Commit staged (0)"
        assert not commit_button.display
        assert zero_copy.display
        assert _text(zero_copy) == "Stage at least one session note to commit"


@pytest.mark.asyncio
async def test_commit_form_is_binding_keyed_validates_inline_and_emits_typed_intents() -> (
    None
):
    binding_key = object()
    draft = _commit_draft_projection(
        binding_key=binding_key,
        branch="refs/heads/feature/[literal]",
        staged_note_count=2,
        body="Preserved body",
    )
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test() as pilot:
        panel.render_commit_availability(draft)
        panel.query_one("#file-notes-git-commit-staged", Button).press()
        await pilot.pause()

        assert panel.commit_phase == "form"
        assert not panel.query_one("#file-notes-git-list-surface").display
        workflow = panel.query_one("#file-notes-git-commit-workflow")
        assert workflow.display
        assert not workflow.query("#file-notes-git-back")
        assert (
            _text(panel.query_one("#file-notes-git-commit-form-meta", Static))
            # task-32265: the short branch name, not the ref, on the
            # pre-commit disclosure.
            == "Branch: feature/[literal] · 2 session notes staged"
        )
        subject = panel.query_one("#file-notes-git-commit-subject", Input)
        body = panel.query_one("#file-notes-git-commit-body-input", TextArea)
        assert subject.has_focus
        assert body.text == "Preserved body"
        assert app.messages[0].__class__.__name__ == "CommitStagedRequested"
        assert app.messages[0].binding_key is binding_key

        subject.value = "   "
        panel.query_one("#file-notes-git-commit-review", Button).press()
        await pilot.pause()
        assert panel.commit_phase == "form"
        assert subject.has_focus
        subject_error = panel.query_one(
            "#file-notes-git-commit-subject-error",
            Static,
        )
        assert subject_error.display
        assert _text(subject_error) == "Commit subject is required."
        assert not any(
            message.__class__.__name__ == "ReviewCommitRequested"
            for message in app.messages
        )

        subject.value = "Exact subject"
        body.load_text("Exact [body]\nsecond line")
        await pilot.pause()
        draft_messages = tuple(
            message
            for message in app.messages
            if message.__class__.__name__ == "CommitDraftChanged"
        )
        assert draft_messages
        assert draft_messages[-1].binding_key is binding_key
        assert draft_messages[-1].subject == "Exact subject"
        assert draft_messages[-1].body == "Exact [body]\nsecond line"

        panel.query_one("#file-notes-git-commit-review", Button).press()
        await pilot.pause()
        review_request = next(
            message
            for message in reversed(app.messages)
            if message.__class__.__name__ == "ReviewCommitRequested"
        )
        assert review_request.binding_key is binding_key
        assert review_request.subject == "Exact subject"
        assert review_request.body == "Exact [body]\nsecond line"
        assert panel.commit_phase == "checking"
        assert (
            _text(panel.query_one("#file-notes-git-commit-checking-copy", Static))
            == "Checking commit..."
        )

        await pilot.press("escape")
        await pilot.pause()
        assert panel.commit_phase == "list"
        assert panel.query_one("#file-notes-git-list-surface").display
        assert app.messages[-1].__class__.__name__ == "CancelCommitRequested"
        assert app.messages[-1].from_phase == "checking"

        panel.render_commit_form(
            _commit_draft_projection(
                binding_key=binding_key,
                subject="Exact subject",
                body="Exact body",
                body_error="Commit body cannot be previewed safely.",
            )
        )
        await pilot.pause()
        assert body.has_focus
        assert (
            _text(panel.query_one("#file-notes-git-commit-body-error", Static))
            == "Commit body cannot be previewed safely."
        )


@pytest.mark.asyncio
async def test_commit_availability_refresh_cannot_replace_the_active_binding_draft() -> (
    None
):
    binding_a = object()
    binding_b = object()
    draft_a = _commit_draft_projection(
        binding_key=binding_a,
        subject="Initial A",
        body="Initial A body",
    )
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test() as pilot:
        panel.render_commit_availability(draft_a)
        panel.query_one("#file-notes-git-commit-staged", Button).press()
        await pilot.pause()

        subject = panel.query_one("#file-notes-git-commit-subject", Input)
        body = panel.query_one("#file-notes-git-commit-body-input", TextArea)
        subject.value = "Edited A"
        body.load_text("Edited A body")
        await pilot.pause()
        draft_intent_count = sum(
            message.__class__.__name__ == "CommitDraftChanged"
            for message in app.messages
        )

        # An ordinary stale/list refresh is presentation-only for the active form,
        # even when the latest list projection belongs to another binding.
        panel.clear_commit_availability()
        panel.render_commit_availability(
            _commit_draft_projection(
                binding_key=binding_a,
                staged_note_count=1,
                subject="Stale A",
                body="Stale A body",
            )
        )
        panel.render_commit_availability(
            _commit_draft_projection(
                binding_key=binding_b,
                staged_note_count=3,
                subject="Initial B",
                body="Initial B body",
            )
        )
        await pilot.pause()

        assert subject.value == "Edited A"
        assert body.text == "Edited A body"
        assert (
            sum(
                message.__class__.__name__ == "CommitDraftChanged"
                for message in app.messages
            )
            == draft_intent_count
        )

        panel.query_one("#file-notes-git-commit-review", Button).press()
        await pilot.pause()
        request = next(
            message
            for message in reversed(app.messages)
            if message.__class__.__name__ == "ReviewCommitRequested"
        )
        assert request.binding_key is binding_a
        assert request.subject == "Edited A"
        assert request.body == "Edited A body"


@pytest.mark.asyncio
async def test_commit_binding_invalidation_clears_list_and_workflow_drafts() -> None:
    binding_a = object()
    binding_b = object()
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test() as pilot:
        panel.render_commit_availability(
            _commit_draft_projection(
                binding_key=binding_a,
                subject="Draft A",
            )
        )
        panel.query_one("#file-notes-git-commit-staged", Button).press()
        await pilot.pause()
        panel.render_commit_availability(
            _commit_draft_projection(
                binding_key=binding_b,
                subject="Draft B",
            )
        )

        panel.invalidate_commit_binding()
        await pilot.pause()
        assert panel.commit_phase == "list"
        assert not panel.query_one(
            "#file-notes-git-commit-staged",
            Button,
        ).display
        assert panel.query_one("#file-notes-git-back", Button).has_focus

        panel.render_commit_availability(
            _commit_draft_projection(
                binding_key=binding_b,
                subject="Fresh B",
            )
        )
        panel.query_one("#file-notes-git-commit-staged", Button).press()
        await pilot.pause()
        assert (
            panel.query_one(
                "#file-notes-git-commit-subject",
                Input,
            ).value
            == "Fresh B"
        )
        activation = next(
            message
            for message in reversed(app.messages)
            if message.__class__.__name__ == "CommitStagedRequested"
        )
        assert activation.binding_key is binding_b


@pytest.mark.asyncio
async def test_commit_binding_invalidation_cancels_deferred_form_focus() -> None:
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test() as pilot:
        panel.render_commit_form(
            _commit_draft_projection(
                binding_key=object(),
                subject="Stale draft",
            )
        )
        panel.invalidate_commit_binding()

        await pilot.pause()
        subject = panel.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        assert panel.commit_phase == "list"
        assert not subject.has_focus
        assert panel.query_one("#file-notes-git-back", Button).has_focus


@pytest.mark.asyncio
async def test_programmatic_commit_form_projection_emits_no_draft_intent() -> None:
    binding_key = object()
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test() as pilot:
        panel.render_commit_form(
            _commit_draft_projection(
                binding_key=binding_key,
                subject="Projected subject",
                body="Projected body",
            )
        )
        await pilot.pause()
        assert not any(
            message.__class__.__name__ == "CommitDraftChanged"
            for message in app.messages
        )

        panel.render_commit_form(
            _commit_draft_projection(
                binding_key=binding_key,
                subject="Corrected subject",
                body="Corrected body",
                body_error="Literal error",
            )
        )
        await pilot.pause()
        assert not any(
            message.__class__.__name__ == "CommitDraftChanged"
            for message in app.messages
        )


@pytest.mark.asyncio
async def test_commit_review_is_literal_complete_and_discloses_included_notes() -> None:
    long_path = (
        "folder/[literal]/" + "very-long-segment/" * 5 + "note.md\\nvisible-control"
    )
    projection = _commit_review_projection(
        paths=(
            ("New", "new-note.md"),
            ("Modified", long_path),
            ("Deleted", "deleted-note.md"),
            ("Moved", "old/place.md → new/place.md"),
        )
    )
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    async with _PanelHarness(panel).run_test(size=(80, 30)) as pilot:
        panel.render_commit_review(projection)
        await pilot.pause()

        assert panel.commit_phase == "review"
        for section in ("what", "where", "impact", "recovery"):
            assert (
                _text(
                    panel.query_one(
                        f"#file-notes-git-commit-review-{section}-heading",
                        Static,
                    )
                )
                == section.title()
            )
        technical = panel.query_one(
            "#file-notes-git-commit-review-technical",
            Collapsible,
        )
        assert technical.title == "Technical details"
        assert technical.collapsed
        assert (
            _text(
                panel.query_one(
                    "#file-notes-git-commit-review-repository",
                    Static,
                )
            )
            == "Repository: /canonical/repository"
        )
        assert _text(
            panel.query_one("#file-notes-git-commit-review-branch", Static)
        ) == (f"Branch: feature/[literal] · Parent: {'a' * 40}")  # task-32265
        message = panel.query_one(
            "#file-notes-git-commit-review-message",
            Static,
        )
        assert _text(message) == "Summarize [review]\n\nKeep exact body.\n"
        assert not message._render_markup
        author = panel.query_one(
            "#file-notes-git-commit-review-identity-primary",
            Static,
        )
        committer = panel.query_one(
            "#file-notes-git-commit-review-identity-secondary",
            Static,
        )
        assert _text(author) == "Author: [Author] <author@example.test>"
        assert _text(committer) == ("Committer: [Committer] <committer@example.test>")
        assert not author._render_markup
        assert not committer._render_markup
        assert (
            _text(panel.query_one("#file-notes-git-commit-review-promise", Static))
            == "4 session notes will be committed; unrelated changes untouched"
        )
        assert _text(
            panel.query_one("#file-notes-git-commit-review-scope", Static)
        ) == (
            "No unrelated staged content will be committed; "
            "Chatbook will select no unrelated worktree paths"
        )
        assert (
            _text(
                panel.query_one("#file-notes-git-commit-review-change-counts", Static)
            )
            == "Changes: New 1 · Modified 1 · Deleted 1 · Moved 1"
        )
        assert _text(
            panel.query_one("#file-notes-git-commit-review-policy", Static)
        ) == ("Commit policy: Git hooks will not run · Commit will be unsigned")
        assert _text(
            panel.query_one(
                "#file-notes-git-commit-review-complete-state",
                Static,
            )
        ) == (
            "Included notes use their complete staged file state, "
            "not only edits made in Chatbook"
        )
        assert _text(
            panel.query_one(
                "#file-notes-git-commit-review-recovery",
                Static,
            )
        ) == (
            "Edit message or cancel before the commit starts. If the result "
            "is uncertain, Check again verifies without retrying."
        )
        for selector in (
            "#file-notes-git-commit-review-repository",
            "#file-notes-git-commit-review-branch",
            "#file-notes-git-commit-review-policy",
            "#file-notes-git-commit-review-complete-state",
            "#file-notes-git-commit-review-recovery",
        ):
            assert technical not in panel.query_one(selector).ancestors
        assert (
            _text(
                panel.query_one(
                    "#file-notes-git-commit-review-worktree-identity",
                    Static,
                )
            )
            == "Worktree identity: 1:2"
        )
        assert (
            _text(
                panel.query_one(
                    "#file-notes-git-commit-review-git-directory",
                    Static,
                )
            )
            == "Git directory: /canonical/repository/.git · identity 1:2"
        )
        assert (
            _text(
                panel.query_one(
                    "#file-notes-git-commit-review-git-common-directory",
                    Static,
                )
            )
            == "Git common directory: /canonical/repository/.git · identity 1:2"
        )

        disclosure = panel.query_one(
            "#file-notes-git-commit-included-toggle",
            Button,
        )
        assert str(disclosure.label) == "Show included notes (4)"
        disclosure.press()
        await pilot.pause()
        assert str(disclosure.label) == "Hide included notes"
        notes = panel.query_one(
            "#file-notes-git-commit-included-notes",
            ListView,
        )
        assert notes.display
        notes.index = 1
        notes.focus()
        await pilot.pause()
        selected = panel.query_one(
            "#file-notes-git-commit-included-selected",
            Static,
        )
        assert _text(selected) == f"Modified: {long_path}"
        assert not selected._render_markup


@pytest.mark.parametrize(
    "mismatch",
    ("subset", "reordered", "substituted"),
)
def test_commit_review_note_projection_rejects_authority_mismatch(
    mismatch: str,
) -> None:
    valid = _commit_review_projection()
    review = valid.review
    included_notes = valid.included_notes
    if mismatch == "subset":
        mismatched_notes = included_notes[:1]
    elif mismatch == "reordered":
        mismatched_notes = tuple(reversed(included_notes))
    else:
        note_type = _panel_projection_type("CommitReviewNoteProjection")
        replacement = CommitIncludedNote(
            group_id=review.included_notes[0].group_id,
            display_text="substituted/path.md",
            change_type=review.included_notes[0].change_type,
        )
        mismatched_notes = (
            note_type(note=replacement),
            *included_notes[1:],
        )

    projection_type = _panel_projection_type("CommitPanelReviewProjection")
    with pytest.raises(ValueError, match="exactly match"):
        projection_type(
            review=review,
            repository=valid.repository,
            included_notes=mismatched_notes,
        )


@pytest.mark.parametrize("size", [(80, 30), (40, 20)])
@pytest.mark.asyncio
async def test_commit_footer_keeps_disclosure_edit_cancel_confirm_order_and_geometry(
    size: tuple[int, int],
) -> None:
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test(size=size) as pilot:
        # Let Textual's initial screen focus settle before exercising the
        # feature-owned review transition. Otherwise the screen's one-time
        # autofocus may race the review callback and focus the scroll owner.
        await pilot.pause()
        panel.render_commit_review(_commit_review_projection())
        await pilot.pause()

        disclosure = panel.query_one(
            "#file-notes-git-commit-included-toggle",
            Button,
        )
        technical = panel.query_one(
            "#file-notes-git-commit-review-technical",
            Collapsible,
        )
        technical_title = technical.query_one("CollapsibleTitle", Widget)
        edit = panel.query_one("#file-notes-git-commit-edit", Button)
        cancel = panel.query_one("#file-notes-git-commit-cancel", Button)
        confirm = panel.query_one("#file-notes-git-commit-confirm", Button)
        footer = panel.query_one("#file-notes-git-commit-footer")
        # The review focuses Edit after a refresh; one pause need not cover it.
        await _wait_until(pilot, lambda: edit.has_focus, "review did not focus Edit")
        assert not confirm.has_focus

        await pilot.press("shift+tab")
        assert technical_title.has_focus
        assert technical.collapsed
        await pilot.press("enter")
        await pilot.pause()
        assert not technical.collapsed
        assert technical_title.has_focus
        # TASK-34000.30 (N-36): "Show staged diff" sits beside "Show included
        # notes (N)", so it is the stop between that disclosure and Technical
        # details, both ways.
        staged_diff = panel.query_one(
            "#file-notes-git-commit-review-diff-toggle",
            Button,
        )
        await pilot.press("shift+tab")
        assert staged_diff.has_focus
        await pilot.press("shift+tab")
        assert disclosure.has_focus
        await pilot.press("tab")
        assert staged_diff.has_focus
        await pilot.press("tab")
        assert technical_title.has_focus
        await pilot.press("enter")
        await pilot.pause()
        assert technical.collapsed
        await pilot.press("tab")
        assert edit.has_focus
        await pilot.press("tab")
        assert cancel.has_focus
        await pilot.press("tab")
        assert confirm.has_focus

        if size[0] == 40:
            body = panel.query_one(
                "#file-notes-git-commit-body",
                VerticalScroll,
            )
            for section in ("what", "where", "impact", "recovery"):
                heading = panel.query_one(
                    f"#file-notes-git-commit-review-{section}-heading",
                    Static,
                )
                heading.scroll_visible(animate=False)
                await pilot.pause()
                assert heading in app.screen._compositor.visible_widgets
                assert heading.region.x >= body.region.x
                assert heading.region.right <= body.region.right
                assert section.title() in app.export_screenshot()
            technical_title.scroll_visible(animate=False)
            await pilot.pause()
            assert technical_title in app.screen._compositor.visible_widgets
            screenshot = app.export_screenshot()
            assert "Technical" in screenshot
            assert "details" in screenshot
            assert edit.region.y == cancel.region.y
            assert confirm.region.y > edit.region.y
            assert confirm.region.x == footer.content_region.x
            assert confirm.region.right == footer.content_region.right
        else:
            assert edit.region.y == cancel.region.y == confirm.region.y


@pytest.mark.asyncio
async def test_medium_commit_review_transition_reliably_focuses_edit() -> None:
    """Stress the mounted form-to-review focus handoff at medium width."""
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    draft = _commit_draft_projection(subject="Stable focus")
    review = _commit_review_projection()

    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        for _iteration in range(25):
            panel.render_commit_form(draft)
            await pilot.pause()
            panel.render_commit_review(review)
            await pilot.pause()
            assert panel.query_one(
                "#file-notes-git-commit-edit",
                Button,
            ).has_focus


@pytest.mark.asyncio
async def test_commit_review_enter_escape_cancel_and_execution_are_state_aware() -> (
    None
):
    binding_key = object()
    draft = _commit_draft_projection(
        binding_key=binding_key,
        subject="Reviewed subject",
    )
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test() as pilot:
        panel.render_commit_availability(draft)
        # The form opens when the panel handles the press and focuses its
        # subject after a refresh. A key sent before that lands misses the
        # form, and Review focused before it loses focus to it (TASK-38693).
        subject = panel.query_one("#file-notes-git-commit-subject", Input)
        review = panel.query_one("#file-notes-git-commit-review", Button)
        panel.query_one("#file-notes-git-commit-staged", Button).press()
        await _wait_until(pilot, lambda: subject.has_focus, "form did not focus")
        await pilot.press("escape")
        await pilot.pause()
        assert panel.commit_phase == "list"
        assert app.messages[-1].__class__.__name__ == "CancelCommitRequested"
        assert app.messages[-1].from_phase == "form"
        panel.query_one("#file-notes-git-commit-staged", Button).press()
        await _wait_until(pilot, lambda: subject.has_focus, "form did not focus")
        review.focus()
        await _wait_until(pilot, lambda: review.has_focus, "Review not focused")
        await pilot.press("enter")
        await pilot.pause()
        assert panel.commit_phase == "checking"
        assert not any(
            message.__class__.__name__ == "ConfirmCommitRequested"
            for message in app.messages
        )

        panel.render_commit_review(_commit_review_projection())
        await pilot.pause()
        assert panel.query_one("#file-notes-git-commit-edit", Button).has_focus
        await pilot.press("enter")
        await pilot.pause()
        assert panel.commit_phase == "form"
        assert app.messages[-1].__class__.__name__ == ("EditCommitMessageRequested")
        assert not any(
            message.__class__.__name__ == "ConfirmCommitRequested"
            for message in app.messages
        )

        panel.render_commit_review(_commit_review_projection())
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert panel.commit_phase == "form"
        assert app.messages[-1].__class__.__name__ == ("EditCommitMessageRequested")

        panel.render_commit_review(_commit_review_projection())
        panel.query_one("#file-notes-git-commit-cancel", Button).press()
        await pilot.pause()
        assert panel.commit_phase == "list"
        assert app.messages[-1].__class__.__name__ == "CancelCommitRequested"
        assert app.messages[-1].from_phase == "review"

        panel.render_commit_review(_commit_review_projection())
        await pilot.pause()
        panel.query_one("#file-notes-git-commit-confirm", Button).focus()
        await pilot.press("enter")
        await pilot.pause()
        assert panel.commit_phase == "confirming"
        assert app.messages[-1].__class__.__name__ == ("ConfirmCommitRequested")
        await pilot.press("escape")
        await pilot.pause()
        # Confirming remains visible until the workspace proves that the
        # retained operation accepted this pre-child cancellation request.
        assert panel.commit_phase == "confirming"
        assert app.messages[-1].__class__.__name__ == "CancelCommitRequested"
        assert app.messages[-1].from_phase == "confirming"

        execution_type = _panel_projection_type("CommitExecutionProjection")
        panel.render_commit_executing(execution_type(staged_note_count=2))
        message_count = len(app.messages)
        await pilot.press("escape")
        await pilot.pause()
        assert panel.commit_phase == "executing"
        assert len(app.messages) == message_count


@pytest.mark.asyncio
async def test_commit_result_copy_is_scrollable_unelided_and_uncertainty_is_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uncertain_copy = (
        "Commit may have succeeded. Git actions are disabled until the "
        "repository is checked. Run git status and git log -1, then choose "
        "Check again."
    )
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test(size=(40, 20)) as pilot:
        execution_type = _panel_projection_type("CommitExecutionProjection")
        panel.render_commit_checking()
        assert (
            _text(panel.query_one("#file-notes-git-commit-checking-copy", Static))
            == "Checking commit..."
        )
        panel.render_commit_executing(execution_type(staged_note_count=2))
        assert (
            _text(panel.query_one("#file-notes-git-commit-execution-title", Static))
            == "Committing 2 session notes..."
        )
        assert (
            _text(panel.query_one("#file-notes-git-commit-execution-detail", Static))
            == "Git is updating the branch; cancellation is unavailable."
        )

        fit_calls: list[str] = []

        def record_fit(text: str, width: int) -> str:
            fit_calls.append(f"{width}:{text}")
            return text

        def record_fixed_regions() -> None:
            fit_calls.append("fixed-regions")

        monkeypatch.setattr(git_panel_module, "_fit_two_line_copy", record_fit)
        monkeypatch.setattr(panel, "_fit_fixed_regions", record_fixed_regions)

        outcomes = (
            CommitOutcome(
                "succeeded",
                "Committed 2 session notes as abcdef123456; "
                "unrelated changes untouched.",
                qualification=(
                    "No unrelated staged content was committed; "
                    "Chatbook selected no unrelated worktree paths."
                ),
                committed_note_count=2,
            ),
            CommitOutcome(
                "failed_unchanged",
                "Git did not create a commit; branch and staged state are unchanged.",
            ),
            CommitOutcome(
                "blocked",
                "Configure Git user.name and user.email, then review again.",
            ),
            CommitOutcome("uncertain", uncertain_copy),
        )
        for outcome in outcomes:
            panel.render_commit_result(
                _commit_result_projection(
                    outcome,
                    can_check_again=(True if outcome.state == "uncertain" else None),
                )
            )
            assert (
                _text(panel.query_one("#file-notes-git-commit-result-message", Static))
                == outcome.message
            )
            assert not fit_calls

        assert panel.commit_phase == "result"
        assert (
            _text(panel.query_one("#file-notes-git-commit-result-state", Static))
            == "Uncertain"
        )
        footer_buttons = tuple(
            button
            for button in panel.query_one("#file-notes-git-commit-footer").query(Button)
            if button.display
        )
        assert tuple(str(button.label) for button in footer_buttons) == ("Check again",)
        assert not footer_buttons[0].disabled
        footer_buttons[0].press()
        await pilot.pause()
        assert app.messages[-1].__class__.__name__ == ("CheckCommitAgainRequested")
        result_body = panel.query_one("#file-notes-git-commit-body")
        assert isinstance(result_body, VerticalScroll)
        assert result_body.styles.overflow_y == "auto"
        assert result_body.region.height >= 1


@pytest.mark.parametrize("size", [(80, 30), (40, 20)])
@pytest.mark.parametrize("can_check_again", [False, True])
@pytest.mark.asyncio
async def test_commit_uncertain_recovery_has_literal_reason_and_visible_focus(
    size: tuple[int, int],
    can_check_again: bool,
) -> None:
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test(size=size) as pilot:
        panel.query_one("#file-notes-git-back", Button).focus()
        panel.render_commit_result(
            _commit_result_projection(
                CommitOutcome(
                    "uncertain",
                    "Commit outcome is uncertain. Inspect Git before retrying.",
                ),
                can_check_again=can_check_again,
            )
        )
        await pilot.pause()

        check_again = panel.query_one(
            "#file-notes-git-commit-check-again",
            Button,
        )
        reason = panel.query_one(
            "#file-notes-git-commit-check-again-reason",
            Static,
        )
        result_body = panel.query_one(
            "#file-notes-git-commit-body",
            VerticalScroll,
        )
        assert check_again.display
        assert not check_again.disabled
        await _wait_until(
            pilot,
            lambda: check_again.has_focus,
            "uncertain recovery action did not receive focus",
        )
        assert not panel.query_one("#file-notes-git-back", Button).has_focus

        if can_check_again:
            assert not reason.display
        else:
            assert reason.display
            assert _text(reason) == (
                "Check again performs a proof-only recheck and never starts "
                "a new commit. If the exact Git child is still settling or "
                "Git has a relevant lock or operation, the result remains "
                "uncertain."
            )
            assert reason.content_region.height >= 1
            assert result_body.can_focus
            assert result_body.styles.overflow_y == "auto"
            assert all(
                not isinstance(node, Widget) or node.display
                for node in result_body.ancestors_with_self
            )
        message_count = len(app.messages)
        check_again.press()
        await pilot.pause()
        assert len(app.messages) == message_count + 1
        assert app.messages[-1].__class__.__name__ == ("CheckCommitAgainRequested")


@pytest.mark.asyncio
async def test_return_to_commit_list_keeps_result_until_called_then_focuses_row() -> (
    None
):
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_status(
            _status(
                _row("owned", group_id=1, unstage_eligible=True),
                _row("owned", group_id=2, unstage_eligible=True),
            )
        )
        panel.render_commit_review(_commit_review_projection())
        panel.render_commit_result(
            _commit_result_projection(
                CommitOutcome(
                    "succeeded",
                    "Committed 2 session notes; unrelated changes untouched.",
                    committed_note_count=2,
                )
            )
        )
        await pilot.pause()
        assert panel.commit_phase == "result"
        assert panel.query_one(
            "#file-notes-git-commit-result",
        ).display

        panel.return_to_commit_list(preferred_group_id=2)
        row_list = panel.query_one("#file-notes-git-rows", ListView)
        await _wait_until(
            pilot,
            lambda: (
                len(panel.query(".file-notes-git-row")) == 2
                and row_list.display
                and row_list.has_focus
            ),
            "commit list rows and requested focus did not settle",
        )
        assert panel.commit_phase == "list"
        assert row_list.has_focus
        assert row_list.index == 1
        assert panel.selected_group_id == 2
        assert panel._commit_review is None
        assert panel._commit_result is None
        assert panel._commit_notes == ()


@pytest.mark.asyncio
async def test_return_to_empty_commit_list_after_cancelled_result_focuses_back() -> (
    None
):
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_commit_result(
            _commit_result_projection(
                CommitOutcome("cancelled", "Commit cancelled safely.")
            )
        )
        await pilot.pause()
        assert panel.commit_phase == "result"

        panel.return_to_commit_list()
        await pilot.pause()
        assert panel.commit_phase == "list"
        assert panel.query_one("#file-notes-git-back", Button).has_focus


@pytest.mark.asyncio
async def test_panel_renders_repository_scope_and_complete_file_state() -> None:
    panel = LibraryFileNotesGitPanel()
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_status(_status(_row("unstaged", stage_action="stage")))
        await pilot.pause()

        assert (
            _text(panel.query_one("#file-notes-git-title", Static))
            == "Review session changes"
        )
        assert "/canonical/repository" in _text(
            panel.query_one("#file-notes-git-repository", Static)
        )
        assert "feature/session-git" in _text(
            panel.query_one("#file-notes-git-repository", Static)
        )
        assert (
            _text(panel.query_one("#file-notes-git-scope", Static))
            == "Review and commit only notes changed during this Chatbook session."
        )
        assert _text(panel.query_one("#file-notes-git-guide", Static)) == (
            "Up/Down select · Tab actions · Enter run · Esc back"
        )
        assert _text(panel.query_one("#file-notes-git-status", Static)).startswith(
            "Status: CURRENT · READY"
        )


@pytest.mark.parametrize(
    ("latest_action", "verb"),
    [
        ("created", "CREATED"),
        ("modified", "EDITED"),
        ("moved", "MOVED"),
        ("deleted", "DELETED"),
        ("restored", "RESTORED"),
    ],
)
@pytest.mark.asyncio
async def test_rows_project_note_intent_on_a_separate_primary_line(
    latest_action: SessionChangeAction,
    verb: str,
) -> None:
    row = _row(
        "unstaged",
        latest_action=latest_action,
        source_path="folder/before.md",
        destination_path=("folder/after.md" if latest_action == "moved" else None),
        stage_action="stage",
    )
    panel = LibraryFileNotesGitPanel()
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_status(_status(row))
        await pilot.pause()

        primary = _text(panel.query_one(".file-notes-git-row-primary", Static))
        semantic = _text(panel.query_one(".file-notes-git-row-secondary", Static))
        assert primary.startswith(verb)
        assert "folder/before.md" in primary
        if latest_action == "moved":
            assert "-> folder/after.md" in primary
        assert semantic == "READY TO STAGE · Git: unstaged"


@pytest.mark.parametrize(
    ("changes", "state", "expected_primary", "expected_secondary"),
    [
        (
            (
                SessionChange("created", "draft.md"),
                SessionChange("deleted", "draft.md"),
            ),
            "unstaged",
            "DELETED   draft.md",
            "READY TO STAGE · Git: unstaged",
        ),
        (
            (
                SessionChange("deleted", "restored.md"),
                SessionChange("restored", "restored.md"),
            ),
            "unstaged",
            "RESTORED  restored.md",
            "READY TO STAGE · Git: unstaged",
        ),
        (
            (SessionChange("modified", "unchanged.md"),),
            "clean",
            "EDITED    unchanged.md",
            "NO ACTION · matches HEAD",
        ),
        (
            (
                SessionChange("moved", "original.md", "middle.md"),
                SessionChange("moved", "middle.md", "final.md"),
            ),
            "unstaged",
            "MOVED     original.md -> final.md",
            "READY TO STAGE · Git: unstaged",
        ),
    ],
)
@pytest.mark.asyncio
async def test_coalesced_histories_project_latest_note_intent(
    changes: tuple[SessionChange, ...],
    state: SessionGitRowState,
    expected_primary: str,
    expected_secondary: str,
) -> None:
    (group,) = coalesce_session_changes(
        tuple(
            SequencedSessionChange(sequence, change)
            for sequence, change in enumerate(changes, 1)
        )
    )
    row = SessionGitRow(
        group,
        state,
        stage_action="stage" if state == "unstaged" else None,
    )
    panel = LibraryFileNotesGitPanel()
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_status(_status(row))
        await pilot.pause()

        assert (
            _text(panel.query_one(".file-notes-git-row-primary", Static))
            == expected_primary
        )
        assert (
            _text(panel.query_one(".file-notes-git-row-secondary", Static))
            == expected_secondary
        )


@pytest.mark.asyncio
async def test_repository_path_controls_and_rich_markup_are_display_only() -> None:
    malicious_path = "/repo[bold red]OWNED[/bold red]\nFAKE TRUST\t\x1b"
    identity = FileSystemIdentity(1, 2)
    repository = RepositoryIdentity(
        worktree_root=malicious_path,
        git_dir=f"{malicious_path}/.git",
        git_common_dir=f"{malicious_path}/.git",
        worktree_identity=identity,
        git_dir_identity=identity,
        git_common_dir_identity=identity,
    )
    status = SessionGitStatus(
        binding_generation=1,
        status_generation=1,
        state="ready",
        rows=(_row("unstaged", stage_action="stage"),),
        repository=repository,
        head=HeadIdentity.attached("main", "a" * 40),
    )
    panel = LibraryFileNotesGitPanel()
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_status(status)
        await pilot.pause()

        rendered = _text(panel.query_one("#file-notes-git-repository", Static))
        assert "repo[bold red]OWNED[/bold red]\\nFAKE TRUST\\t\\x1b" in rendered
        assert "\x1b" not in rendered
        assert status.repository is not None
        assert status.repository.worktree_root == malicious_path


@pytest.mark.asyncio
async def test_trust_dialog_escapes_repository_path_controls_and_markup() -> None:
    malicious_path = "/repo[bold red]OWNED[/bold red]\nFAKE TRUST\t\x1b"
    app = _DialogHarness(SessionGitTrustDialog(malicious_path))
    async with app.run_test() as pilot:
        await pilot.pause()

        rendered = _text(app.dialog.query_one(".dialog-message", Label))
        assert r"repo\[bold red]OWNED\[/bold red]\nFAKE TRUST\t\x1b" in rendered
        assert "\x1b" not in rendered


@pytest.mark.parametrize(
    "size",
    [(150, 42), (70, 28), (70, 24), (40, 20)],
)
@pytest.mark.asyncio
async def test_focused_controls_keep_complete_labels_and_fit(
    size: tuple[int, int],
) -> None:
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    async with _PanelHarness(panel).run_test(size=size) as pilot:
        panel.render_untrusted("/repo")
        await pilot.pause()
        await _assert_visible_panel_buttons_fit(panel, pilot)

        panel.render_status(
            _status(
                _row(
                    "owned_newer_edits",
                    stage_action="stage_update",
                    unstage_eligible=True,
                )
            )
        )
        await pilot.pause()
        await _assert_visible_panel_buttons_fit(panel, pilot)


@pytest.mark.asyncio
async def test_action_controls_fit_from_visible_label_cells_and_recompute() -> None:
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    async with _PanelHarness(panel).run_test(size=(70, 28)) as pilot:
        panel.render_untrusted("/repo")
        await pilot.pause()
        assert not panel.has_class("-stack-actions")

        # task-32553 shortened this header's back cue from "Back to
        # navigator" (17 cells) to "‹ Files" (7), so the untrusted header now
        # needs exactly 33 cells ("‹ Files" 7+2 plus "Trust and check status"
        # 22+2) where it needed 43, and the flip moved from between 40 and 70
        # columns to between 32 and 33. The WIDTH is re-picked, not the rule,
        # and 33/32 pins the flip exactly -- the old test crossed it once,
        # with slack on both sides.
        await pilot.resize_terminal(33, 20)
        await pilot.pause()
        assert not panel.has_class("-stack-actions")

        await pilot.resize_terminal(32, 20)
        await pilot.pause()
        assert panel.has_class("-stack-actions")
        await _assert_visible_panel_buttons_fit(panel, pilot)

        panel.render_status(
            _status(
                _row(
                    "owned_newer_edits",
                    stage_action="stage_update",
                    unstage_eligible=True,
                )
            )
        )
        await pilot.pause()
        assert not panel.has_class("-stack-actions")

        # The status render un-stacks at 32 because its own action rows are
        # short, but it also SHOWS `#file-notes-git-bulk-toggle`, whose label
        # ("Show bulk · 1 stage · 1 unstage") is 31 cells wide -- nothing fits
        # 32 columns then, stacked or not.
        # Fit is asserted at a width the panel can actually serve; the
        # narrowest supported one is covered by
        # `test_focused_controls_keep_complete_labels_and_fit[(40, 20)]`.
        await pilot.resize_terminal(70, 28)
        await pilot.pause()
        await _assert_visible_panel_buttons_fit(panel, pilot)


def test_middle_elide_cells_preserves_graphemes_width_and_path_ends() -> None:
    text = "notes/资料/emoji-👩‍💻-very-long-folder/final.md"

    result = _middle_elide_cells(text, 24)

    assert cell_len(result) <= 24
    assert result.startswith("notes/")
    assert result.endswith("final.md")
    assert "..." in result
    assert "👩" not in result or "👩‍💻" in result
    assert "💻" not in result or "👩‍💻" in result
    assert "\u200d" not in result or "👩‍💻" in result

    flag_result = _middle_elide_cells("A🇺🇸BBBB", 6)
    assert cell_len(flag_result) <= 6
    assert ("🇺" in flag_result) == ("🇸" in flag_result)


@pytest.mark.asyncio
async def test_middle_elide_recomputes_mounted_path_labels_after_resize() -> None:
    source = "source/" + "before-folder/" * 2 + "before-note.md"
    destination = "destination/" + "after-folder/" * 2 + "final-note.md"
    row = _row(
        "unstaged",
        stage_action="stage",
        latest_action="moved",
        source_path=source,
        destination_path=destination,
    )
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    async with _PanelHarness(panel).run_test(size=(150, 42)) as pilot:
        panel.render_status(_status(row))
        await pilot.pause()
        primary = panel.query_one(".file-notes-git-row-primary", Static)
        selected = panel.query_one("#file-notes-git-selected-note", Static)
        assert _text(primary) == f"MOVED     {source} -> {destination}"
        assert _text(selected) == f"Selected note: {source} -> {destination}"

        await pilot.resize_terminal(40, 20)
        await pilot.pause()
        assert "..." in _text(primary)
        assert _text(primary).startswith("MOVED")
        assert _text(primary).endswith("final-note.md")
        assert "..." in _text(selected)
        assert _text(selected).startswith("Selected note: ")
        assert _text(selected).endswith("final-note.md")

        await pilot.resize_terminal(150, 42)
        await pilot.pause()
        assert _text(primary) == f"MOVED     {source} -> {destination}"
        assert _text(selected) == f"Selected note: {source} -> {destination}"


@pytest.mark.asyncio
async def test_prepare_session_fixed_regions_remain_visible_at_40_by_20() -> None:
    long_source = "source-leading/" + "deep-session-folder/" * 8 + "before-note.md"
    long_destination = (
        "destination-leading/" + "another-deep-folder/" * 8 + "final-note.md"
    )
    long_reason = "index diagnostic " * 18
    rows = (
        _row(
            "owned_newer_edits",
            group_id=1,
            stage_action="stage_update",
            unstage_eligible=True,
            latest_action="moved",
            source_path=long_source,
            destination_path=long_destination,
        ),
        _row(
            "error",
            group_id=2,
            disabled_reason=long_reason,
        ),
        _row(
            "conflict",
            group_id=3,
            disabled_reason=long_reason,
        ),
        _row(
            "unavailable",
            group_id=4,
            disabled_reason=long_reason,
        ),
        *tuple(
            _row(
                "unstaged",
                group_id=group_id,
                stage_action="stage",
            )
            for group_id in range(5, 12)
        ),
    )
    repository = _repository(
        "/repository/" + "very-long-authority-path/" * 10 + "notes"
    )
    status = SessionGitStatus(
        binding_generation=1,
        status_generation=1,
        state="ready",
        rows=rows,
        repository=repository,
        head=HeadIdentity.attached(
            "feature/very-long-prepare-session-branch/final-note.md",
            "a" * 40,
        ),
    )
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    async with _PanelHarness(panel).run_test(size=(40, 20)) as pilot:
        panel.render_status(status)
        panel.set_current_status("Status: CHECKING — Checking current session notes.")
        panel.set_last_action(
            "Last action: STAGED — 1 session note; unrelated changes untouched."
        )
        await pilot.pause()
        await pilot.pause()

        bounds = panel.content_region
        fixed_selectors = (
            "#file-notes-git-repository",
            "#file-notes-git-status",
            "#file-notes-git-action-status",
            "#file-notes-git-selected-note",
        )
        for selector in fixed_selectors:
            widget = panel.query_one(selector, Static)
            assert widget.display
            assert 0 < widget.region.height <= 2
            assert widget.region.y >= bounds.y
            assert widget.region.bottom <= bounds.bottom
            assert cell_len(_text(widget)) <= (
                widget.content_region.width * widget.region.height
            )

        list_view = panel.query_one("#file-notes-git-rows", ListView)
        assert list_view.region.height >= 1
        assert (
            list_view.region.bottom
            <= panel.query_one(
                "#file-notes-git-status",
                Static,
            ).region.y
        )
        for item in panel.query(".file-notes-git-row"):
            assert item.region.height == 2

        primary = _text(panel.query_one(".file-notes-git-row-primary", Static))
        assert primary.startswith("MOVED")
        assert "source-" in primary
        assert primary.endswith("final-note.md")
        assert "..." in primary
        primary_widget = panel.query_one(
            ".file-notes-git-row-primary",
            Static,
        )
        assert cell_len(primary) <= primary_widget.content_region.width

        selected = panel.query_one("#file-notes-git-selected-note", Static)
        selected_text = _text(selected)
        assert selected_text.startswith("Selected note: ")
        assert selected_text.endswith("final-note.md")
        assert "..." in selected_text

        failure = next(
            widget
            for widget in panel.query(".file-notes-git-row-secondary")
            if _text(widget).startswith("FAILED")
        )
        failure_text = _text(failure)
        assert failure_text.endswith("; retry, Refresh")
        assert cell_len(failure_text) <= failure.content_region.width

        conflict, unavailable = tuple(
            widget
            for widget in panel.query(".file-notes-git-row-secondary")
            if _text(widget).startswith("BLOCKED")
        )
        conflict_text = _text(conflict)
        assert conflict_text == "BLOCKED · Conflict: use Git; Refresh"
        assert cell_len(conflict_text) <= conflict.content_region.width

        unavailable_text = _text(unavailable)
        assert unavailable_text == "BLOCKED · Restore Git first; Refresh"
        assert cell_len(unavailable_text) <= unavailable.content_region.width

        assert (
            _flat_text(panel.query_one("#file-notes-git-status", Static))
            == "Status: CHECKING — Checking current session notes."
        )
        assert _flat_text(panel.query_one("#file-notes-git-action-status", Static)) == (
            "Last action: STAGED — 1 session note; unrelated changes untouched."
        )

        repository_rendered = _rendered_text(
            panel.query_one("#file-notes-git-repository", Static)
        )
        assert repository_rendered.startswith("Repository:")
        assert repository_rendered.endswith("final-note.md")

        selected_rendered = _rendered_text(selected)
        assert selected_rendered.startswith("Selected note:")
        assert selected_rendered.endswith("final-note.md")

        status_rendered = _rendered_text(
            panel.query_one("#file-notes-git-status", Static)
        )
        assert status_rendered.startswith("Status: CHECKING")
        assert status_rendered.endswith("current session notes.")

        action_rendered = _rendered_text(
            panel.query_one("#file-notes-git-action-status", Static)
        )
        assert action_rendered.startswith("Last action: STAGED")
        assert action_rendered.endswith("unrelated changes untouched.")

        panel.set_current_status(
            "Status: STALE · ERROR\nstatus detail\nRetry Refresh.",
            complete=True,
        )
        panel.set_last_action(
            "Last action: FAILED\naction detail\nthen Refresh",
            complete=True,
        )
        await pilot.pause()
        multiline_status = _rendered_text(
            panel.query_one("#file-notes-git-status", Static)
        )
        assert multiline_status.startswith("Status: STALE · ERROR")
        assert multiline_status.endswith("Retry Refresh.")
        assert len(multiline_status.splitlines()) >= 3

        multiline_action = _rendered_text(
            panel.query_one("#file-notes-git-action-status", Static)
        )
        assert multiline_action.startswith("Last action: FAILED")
        assert multiline_action.endswith("then Refresh")
        assert len(multiline_action.splitlines()) >= 3

        await _assert_visible_panel_buttons_fit(panel, pilot)


@pytest.mark.parametrize(
    "state",
    (
        "external_staged",
        "external_partial",
        "ignored",
        "conflict",
        "unsupported",
        "nested_repository",
        "unsafe_closure",
        "ambiguous_lineage",
        "unavailable",
        "error",
    ),
)
def test_row_copy_never_runs_an_empty_or_dot_only_reason_into_its_recovery(
    state: SessionGitRowState,
) -> None:
    """TASK-38693: at 40x20 the row is 37 cells, which once read
    "BLOCKED · .Conflict: use Git; Refresh" and "BLOCKED · ; fix ignore, then
    Refresh". After the state word comes a visible reason or the recovery
    itself, never "." or ";", at every width the short recovery fits."""
    row = _row(state, disabled_reason="index diagnostic " * 18)
    prefix, _detail, _recovery, narrow = git_panel_module._row_secondary_parts(row)
    for width in range(cell_len(prefix + narrow.removeprefix("; ")), 120):
        copy = git_panel_module._row_secondary_copy(row, width)
        assert cell_len(copy) <= width, (width, copy)
        assert copy.startswith(prefix), (width, copy)
        assert copy[len(prefix) : len(prefix) + 1].isalnum(), (width, copy)
        # Every recovery, full or narrow, ends in "Refresh"; dropping it is wrong.
        assert copy.endswith("Refresh"), (width, copy)


@pytest.mark.asyncio
async def test_ready_status_without_rows_renders_explicit_empty_state() -> None:
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_status(_status())
        await pilot.pause()
        empty = panel.query_one("#file-notes-git-empty", Static)
        assert empty.display
        assert _text(empty) == "No current-session Git changes."


@pytest.mark.asyncio
async def test_fixed_region_copy_refits_when_a_child_scrollbar_narrows_it() -> None:
    """TASK-38755: the list surface's scrollbar takes a cell from the
    fixed-region lines without resizing the panel, so the panel's own
    ``on_resize`` never refits them. The copy must still match its fit for the
    new width on the next refresh, not keep the fit for the old one."""
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    detail = "Committed 2 session notes; unrelated changes were untouched. " * 3
    # At 40x15 the empty state just fits the surface; three rows overflow it.
    async with _PanelHarness(panel).run_test(size=(40, 15)) as pilot:
        panel.render_status(_status())
        panel.set_last_action(detail)
        surface = panel.query_one("#file-notes-git-list-surface", VerticalScroll)
        summary = panel.query_one("#file-notes-git-action-status", Static)
        await _wait_until(
            pilot,
            lambda: _text(summary)
            == git_panel_module._fit_two_line_copy(
                detail, summary.content_region.width
            ),
            "summary was never fitted",
        )
        assert not surface.show_vertical_scrollbar
        before = summary.content_region.width

        panel.render_status(
            _status(*(_row("unstaged", group_id=index) for index in range(1, 4)))
        )
        await _wait_until(
            pilot,
            lambda: summary.content_region.width < before,
            "the list surface's scrollbar never narrowed the summary",
        )
        assert panel.content_region.width == 40
        after = summary.content_region.width
        assert git_panel_module._fit_two_line_copy(
            detail, after
        ) != git_panel_module._fit_two_line_copy(detail, before)
        await pilot.pause()
        assert _text(summary) == git_panel_module._fit_two_line_copy(detail, after)


_ROW_REASONS: dict[SessionGitRowState, str] = {
    "conflict": "conflict",
    "unsupported": "skip-worktree",
    "nested_repository": "nested repository",
    "unsafe_closure": "outside session lineage",
    "ambiguous_lineage": "ambiguous lineage",
    "unavailable": "Git unavailable",
    "error": "status failed",
}
_ROW_SEMANTICS: dict[SessionGitRowState, tuple[str, ...]] = {
    "unstaged": ("READY TO STAGE", "Git: unstaged"),
    "owned": ("STAGED", "by Chatbook"),
    "owned_newer_edits": ("UPDATE AVAILABLE", "newer note edits are not staged"),
    "owned_topology_changed": (
        "UPDATE REQUIRED",
        "stage the moved note before unstaging",
    ),
    "external_staged": ("BLOCKED", "already staged outside Chatbook", "Refresh"),
    "external_partial": ("BLOCKED", "already staged outside Chatbook", "Refresh"),
    "clean": ("NO ACTION", "matches HEAD"),
    "ignored": ("BLOCKED", "ignored by Git", "ignore rule", "Refresh"),
    "conflict": ("BLOCKED", "conflict", "outside Chatbook", "Refresh"),
    "unsupported": ("BLOCKED", "skip-worktree", "outside Chatbook", "Refresh"),
    "nested_repository": (
        "BLOCKED",
        "nested repository",
        "outside Chatbook",
        "Refresh",
    ),
    "unsafe_closure": (
        "BLOCKED",
        "outside session lineage",
        "outside Chatbook",
        "Refresh",
    ),
    "ambiguous_lineage": (
        "BLOCKED",
        "ambiguous lineage",
        "outside Chatbook",
        "Refresh",
    ),
    "unavailable": ("BLOCKED", "Git unavailable", "restore Git", "Refresh"),
    "error": ("FAILED", "status failed", "retry", "Refresh"),
}


@pytest.mark.parametrize(
    ("state", "stage_action", "unstage_eligible"),
    [
        ("unstaged", "stage", False),
        ("owned", None, True),
        ("owned_newer_edits", "stage_update", True),
        ("owned_topology_changed", "stage_update", False),
        ("external_staged", None, False),
        ("external_partial", None, False),
        ("clean", None, False),
        ("ignored", None, False),
        ("conflict", None, False),
        ("unsupported", None, False),
        ("nested_repository", None, False),
        ("unsafe_closure", None, False),
        ("ambiguous_lineage", None, False),
        ("unavailable", None, False),
        ("error", None, False),
    ],
)
@pytest.mark.asyncio
async def test_row_action_table_is_driven_by_row_policy(
    state: SessionGitRowState,
    stage_action: SessionGitStageAction | None,
    unstage_eligible: bool,
) -> None:
    row = _row(
        state,
        stage_action=stage_action,
        unstage_eligible=unstage_eligible,
        disabled_reason=_ROW_REASONS.get(state),
    )
    panel = LibraryFileNotesGitPanel()
    async with _PanelHarness(panel).run_test(size=(150, 42)) as pilot:
        panel.render_status(_status(row))
        await pilot.pause()

        stage = panel.query_one("#file-notes-git-stage-selected", Button)
        unstage = panel.query_one("#file-notes-git-unstage-selected", Button)
        assert stage.display is (stage_action is not None)
        if stage_action is not None:
            expected = "Stage update" if stage_action == "stage_update" else "Stage"
            assert str(stage.label) == expected
            assert not stage.disabled
        assert unstage.display is (unstage_eligible and stage_action is None)
        assert panel.query_one("#file-notes-git-stage-all", Button).disabled is (
            stage_action is None
        )
        assert panel.query_one("#file-notes-git-unstage-all", Button).disabled is (
            not unstage_eligible
        )
        row_text = _text(panel.query_one(".file-notes-git-row-secondary", Static))
        assert all(fragment in row_text for fragment in _ROW_SEMANTICS[state])


@pytest.mark.asyncio
async def test_selection_uses_stable_group_id_across_refresh() -> None:
    first = _row("unstaged", group_id=11, stage_action="stage")
    selected = _row("unstaged", group_id=22, stage_action="stage")
    panel = LibraryFileNotesGitPanel()
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_status(_status(first, selected))
        await pilot.pause()
        rows = panel.query_one("#file-notes-git-rows", ListView)
        rows.index = 1
        await pilot.pause()
        assert panel.selected_group_id == 22

        expanded = SessionGitRow(
            SessionChangeGroup(
                group_id=22,
                endpoints=("before.md", "middle.md", "after.md"),
                source_path="before.md",
                destination_path="after.md",
                current_path="after.md",
                latest_action="moved",
                latest_sequence=30,
                move_edges=(
                    ("before.md", "middle.md"),
                    ("middle.md", "after.md"),
                ),
            ),
            "owned_topology_changed",
            stage_action="stage_update",
            disabled_reason="Unstage requires Stage update",
        )
        panel.render_status(_status(expanded, first))
        await pilot.pause()

        assert panel.selected_group_id == 22
        assert rows.index == 0


@pytest.mark.asyncio
async def test_selected_and_bulk_labels_report_selection_and_independent_counts() -> (
    None
):
    first = _row(
        "unstaged",
        group_id=11,
        stage_action="stage",
        source_path="folder/first.md",
    )
    selected = _row(
        "owned_newer_edits",
        group_id=22,
        stage_action="stage_update",
        unstage_eligible=True,
        source_path="folder/second.md",
    )
    panel = LibraryFileNotesGitPanel()
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_status(_status(first, selected))
        await pilot.pause()

        selected_note = panel.query_one("#file-notes-git-selected-note", Static)
        stage_selected = panel.query_one(
            "#file-notes-git-stage-selected",
            Button,
        )
        unstage_selected = panel.query_one(
            "#file-notes-git-unstage-selected",
            Button,
        )
        assert _text(selected_note).startswith("Selected note: ")
        assert "folder/first.md" in _text(selected_note)
        assert str(stage_selected.label) == "Stage"
        assert (
            str(panel.query_one("#file-notes-git-stage-all", Button).label)
            == "Stage all (2)"
        )
        assert (
            str(panel.query_one("#file-notes-git-unstage-all", Button).label)
            == "Unstage all (1)"
        )

        rows = panel.query_one("#file-notes-git-rows", ListView)
        rows.index = 1
        await pilot.pause()
        assert "folder/second.md" in _text(selected_note)
        assert str(stage_selected.label) == "Stage update"
        assert str(unstage_selected.label) == "Unstage"


@pytest.mark.parametrize("size", ((160, 45), (120, 40), (40, 20)))
@pytest.mark.asyncio
async def test_session_git_actions_reveal_only_the_current_next_steps(
    size: tuple[int, int],
) -> None:
    """Verify row and bulk actions use one progressive hierarchy.

    Args:
        size: Terminal dimensions used to mount the Session Git panel.
    """
    first = _row(
        "unstaged",
        group_id=11,
        stage_action="stage",
        source_path="folder/first.md",
    )
    second = _row(
        "owned_newer_edits",
        group_id=22,
        stage_action="stage_update",
        unstage_eligible=True,
        source_path="folder/second.md",
    )
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"

    async with _PanelHarness(panel).run_test(size=size) as pilot:
        panel.render_status(_status(first, second))
        await pilot.pause()

        rows = panel.query_one("#file-notes-git-rows", ListView)
        stage = panel.query_one("#file-notes-git-stage-selected", Button)
        unstage = panel.query_one("#file-notes-git-unstage-selected", Button)
        bulk_toggle = panel.query_one("#file-notes-git-bulk-toggle", Button)
        bulk_actions = panel.query_one("#file-notes-git-bulk-actions")
        stage_all = panel.query_one("#file-notes-git-stage-all", Button)
        unstage_all = panel.query_one("#file-notes-git-unstage-all", Button)

        assert stage.display
        assert str(stage.label) == "Stage"
        assert not unstage.display
        assert bulk_toggle.display
        assert str(bulk_toggle.label) == "Show bulk · 2 stage · 1 unstage"
        assert not bulk_actions.display

        bulk_toggle.press()
        await pilot.pause()
        assert str(bulk_toggle.label) == "Hide bulk · 2 stage · 1 unstage"
        assert bulk_actions.display
        assert stage_all.display
        assert str(stage_all.label) == "Stage all (2)"
        assert unstage_all.display
        assert str(unstage_all.label) == "Unstage all (1)"

        rows.index = 1
        await pilot.pause()
        assert stage.display
        assert str(stage.label) == "Stage update"
        assert not unstage.display

        unstage_all.focus()
        await pilot.pause()
        assert unstage_all.has_focus
        panel.render_status(_status(_row("clean", group_id=22)))
        await pilot.pause()
        assert not bulk_toggle.display
        assert not bulk_actions.display
        assert panel.query_one("#file-notes-git-refresh", Button).has_focus

        await _assert_visible_panel_buttons_fit(panel, pilot)


@pytest.mark.parametrize("state", ["stale", "error"])
@pytest.mark.asyncio
async def test_stale_and_error_retain_rows_but_only_refresh_is_available(
    state: str,
) -> None:
    panel = LibraryFileNotesGitPanel()
    async with _PanelHarness(panel).run_test() as pilot:
        panel.set_last_action("Last action: STAGED — 1 session note staged.")
        panel.render_status(
            _status(
                _row("unstaged", stage_action="stage"),
                state=state,
                message="status failed; retry",
            ),
            retain_rows=True,
        )
        await pilot.pause()

        assert len(panel.query(".file-notes-git-row")) == 1
        assert not panel.query_one("#file-notes-git-refresh", Button).disabled
        assert panel.query_one("#file-notes-git-stage-selected", Button).disabled
        assert panel.query_one("#file-notes-git-stage-all", Button).disabled
        expected = "STALE" if state == "stale" else "STALE · ERROR"
        assert expected in _text(panel.query_one("#file-notes-git-status", Static))
        assert "status failed; retry" in _text(
            panel.query_one("#file-notes-git-status", Static)
        )
        assert (
            _text(panel.query_one("#file-notes-git-action-status", Static))
            == "Last action: STAGED — 1 session note staged."
        )


@pytest.mark.parametrize(
    "authority_loss",
    [
        lambda panel: panel.render_untrusted("/different/repository"),
        lambda panel: panel.render_unavailable(
            "This notes folder is not in a Git worktree."
        ),
        lambda panel: panel.render_status(
            _status(
                state="unavailable",
                message="Git is unavailable; restore Git, then Refresh.",
            )
        ),
    ],
    ids=("untrusted", "discovery-unavailable", "status-unavailable"),
)
@pytest.mark.asyncio
async def test_authority_loss_clears_rows_selection_and_mutation_actions(
    authority_loss: Callable[[LibraryFileNotesGitPanel], None],
) -> None:
    panel = LibraryFileNotesGitPanel()
    async with _PanelHarness(panel).run_test() as pilot:
        panel.render_status(
            _status(
                _row("unstaged", group_id=11, stage_action="stage"),
                _row(
                    "owned",
                    group_id=22,
                    unstage_eligible=True,
                ),
            )
        )
        await pilot.pause()
        rows = panel.query_one("#file-notes-git-rows", ListView)
        rows.index = 1
        await pilot.pause()
        assert panel.selected_group_id == 22

        authority_loss(panel)
        assert len(panel.query(".file-notes-git-row")) == 2
        assert not rows.display
        await _wait_until(
            pilot,
            lambda: len(panel.query(".file-notes-git-row")) == 0,
            "authority loss did not clear rendered rows",
        )

        assert panel.rows == ()
        assert panel.selected_group_id is None
        for selector in (
            "#file-notes-git-stage-selected",
            "#file-notes-git-unstage-selected",
            "#file-notes-git-stage-all",
            "#file-notes-git-unstage-all",
        ):
            button = panel.query_one(selector, Button)
            assert not button.display


@pytest.mark.parametrize(
    ("transition", "safe_selector"),
    [
        (
            lambda panel: panel.render_untrusted("/replacement/repository"),
            "#file-notes-git-trust",
        ),
        (
            lambda panel: panel.render_unavailable("Git discovery failed."),
            "#file-notes-git-back",
        ),
    ],
    ids=("untrusted-prefers-trust", "unavailable-prefers-back"),
)
@pytest.mark.asyncio
async def test_disappearing_mutation_focus_repairs_without_stealing_external_focus(
    transition: Callable[[LibraryFileNotesGitPanel], None],
    safe_selector: str,
) -> None:
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelWithOutsideControlHarness(panel)
    ready = _status(_row("unstaged", stage_action="stage"))
    async with app.run_test() as pilot:
        panel.render_status(ready)
        await pilot.pause()
        stage = panel.query_one("#file-notes-git-stage-selected", Button)
        stage.focus()
        await pilot.pause()
        assert stage.has_focus

        transition(panel)
        await pilot.pause()
        assert panel.query_one(safe_selector, Button).has_focus
        await pilot.press("escape")
        await _wait_until(
            pilot,
            lambda: len(app.messages) == 1,
            "Escape did not emit Back after focus repair",
        )
        assert isinstance(app.messages[0], LibraryFileNotesGitPanel.BackRequested)

        panel.render_status(ready)
        await pilot.pause()
        outside = app.query_one("#outside-panel-control", Button)
        outside.focus()
        await pilot.pause()
        assert outside.has_focus
        transition(panel)
        await pilot.pause()
        assert outside.has_focus


@pytest.mark.asyncio
async def test_row_render_worker_is_registered_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = LibraryFileNotesGitPanel()
    observed_work: list[object] = []

    def capture_worker(work: object, **_kwargs: object) -> None:
        observed_work.append(work)
        if not callable(work):
            getattr(work, "close")()

    async with _PanelHarness(panel).run_test():
        monkeypatch.setattr(panel, "run_worker", capture_worker)
        panel.render_status(_status(_row("unstaged", stage_action="stage")))
        panel.render_unavailable("Git discovery failed.")

        assert len(observed_work) == 2
        assert all(callable(work) for work in observed_work)


@pytest.mark.asyncio
async def test_untrusted_shows_only_trust_action_and_checking_keeps_back_enabled() -> (
    None
):
    panel = LibraryFileNotesGitPanel()
    async with _PanelHarness(panel).run_test() as pilot:
        panel.styles.display = "block"
        panel.render_untrusted("/canonical/repository")
        await pilot.pause()
        visible_actions = {
            button.id
            for button in panel.query(Button)
            if _is_effectively_displayed(button)
        }
        assert visible_actions == {
            "file-notes-git-back",
            "file-notes-git-trust",
        }

        panel.render_checking("/canonical/repository")
        await pilot.pause()
        assert not panel.query_one("#file-notes-git-back", Button).disabled
        assert panel.query_one("#file-notes-git-stage-all", Button).disabled
        assert "Checking" in _text(panel.query_one("#file-notes-git-status", Static))


@pytest.mark.asyncio
async def test_buttons_emit_typed_messages_with_selected_and_bulk_group_ids() -> None:
    panel = LibraryFileNotesGitPanel()
    app = _PanelHarness(panel)
    async with app.run_test() as pilot:
        panel.render_status(
            _status(
                _row("unstaged", group_id=4, stage_action="stage"),
                _row("owned", group_id=8, unstage_eligible=True),
            )
        )
        await pilot.pause()
        panel.query_one("#file-notes-git-bulk-toggle", Button).press()
        await pilot.pause()

        for selector in (
            "#file-notes-git-stage-selected",
            "#file-notes-git-stage-all",
            "#file-notes-git-unstage-all",
            "#file-notes-git-refresh",
            "#file-notes-git-back",
        ):
            expected = len(app.messages) + 1
            panel.query_one(selector, Button).press()
            await _wait_until(
                pilot,
                lambda: len(app.messages) == expected,
                f"{selector} message not posted",
            )

        assert isinstance(app.messages[0], LibraryFileNotesGitPanel.StageRequested)
        assert app.messages[0].group_ids == (4,)
        assert not app.messages[0].bulk
        assert isinstance(app.messages[1], LibraryFileNotesGitPanel.StageRequested)
        assert app.messages[1].group_ids == (4,)
        assert app.messages[1].bulk
        assert isinstance(app.messages[2], LibraryFileNotesGitPanel.UnstageRequested)
        assert app.messages[2].group_ids == (8,)
        assert app.messages[2].bulk
        assert isinstance(app.messages[3], LibraryFileNotesGitPanel.RefreshRequested)
        assert isinstance(app.messages[4], LibraryFileNotesGitPanel.BackRequested)


@pytest.mark.asyncio
async def test_keyboard_moves_rows_and_focus_without_implicit_enter_action() -> None:
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test() as pilot:
        panel.render_status(
            _status(
                _row("unstaged", group_id=4, stage_action="stage"),
                _row("unstaged", group_id=8, stage_action="stage"),
            )
        )
        await pilot.pause()
        rows = panel.query_one("#file-notes-git-rows", ListView)
        rows.focus()
        await pilot.press("down")
        assert panel.selected_group_id == 8
        await pilot.press("enter")
        await pilot.pause()
        assert app.messages == []

        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is not rows
        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.focused is rows

        bulk_toggle = panel.query_one("#file-notes-git-bulk-toggle", Button)
        bulk_toggle.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert panel.query_one("#file-notes-git-bulk-actions").display
        panel.query_one("#file-notes-git-stage-all", Button).focus()
        await pilot.press("enter")
        await _wait_until(pilot, lambda: len(app.messages) == 1, "Enter did not act")
        assert isinstance(app.messages[0], LibraryFileNotesGitPanel.StageRequested)
        assert app.messages[0].group_ids == (4, 8)
        await pilot.press("escape")
        await _wait_until(pilot, lambda: len(app.messages) == 2, "Escape did not Back")
        assert isinstance(app.messages[1], LibraryFileNotesGitPanel.BackRequested)


@pytest.mark.asyncio
async def test_trust_dialog_is_explicit_and_cancel_focused() -> None:
    app = _DialogHarness(SessionGitTrustDialog("/canonical/repository"))
    async with app.run_test() as pilot:
        await pilot.pause()
        dialog = app.dialog
        assert dialog.query_one("#cancel-button", Button).has_focus
        message = _text(dialog.query_one(".dialog-message", Label))
        assert "/canonical/repository" in message
        assert "application process" in message
        assert "configured Git filters" in message
        await pilot.press("escape")
        await pilot.pause()
        assert app.result is False


@pytest.mark.asyncio
async def test_workspace_retains_files_search_and_git_modes_with_back_focus(
    tmp_path: Path,
) -> None:
    root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        files_tree = workspace.query_one("#file-notes-tree", Tree)
        search_tree = workspace.query_one("#file-notes-search-results", Tree)
        search = workspace.query_one("#file-notes-search", Input)
        search_row = workspace.query_one("#file-notes-search-row")
        panel = workspace.query_one(
            "#file-notes-git-panel",
            LibraryFileNotesGitPanel,
        )
        entry = workspace.query_one("#file-notes-session-changes", Button)
        assert str(entry.label) == "Review session changes (2)"
        assert entry.can_focus

        search.value = "needle"
        await _wait_until(pilot, lambda: search_tree.display, "search mode not shown")
        await _show_manage(workspace, pilot)
        entry.press()
        await _wait_until(
            pilot,
            lambda: panel.display and len(git_service.status_calls) == 1,
            "Session Git mode did not open and refresh",
        )
        assert workspace.query_one("#file-notes-tree", Tree) is files_tree
        assert workspace.query_one("#file-notes-search-results", Tree) is search_tree
        assert not files_tree.display
        assert search_tree.display
        assert search_row.display
        assert search.display

        panel.query_one("#file-notes-git-back", Button).press()
        await _wait_until(
            pilot,
            lambda: search_tree.display and entry.has_focus,
            "Back did not restore search mode and Session Git focus",
        )
        assert search.value == "needle"
        assert workspace.query_one("#file-notes-git-panel") is panel
        assert not panel.display
    await workspace.shutdown()
    owner.shutdown()
    replica.close()
    assert root.exists()


@pytest.mark.asyncio
async def test_thousand_unrelated_notes_send_only_three_session_groups_and_restore_files_state(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    unrelated_root = root / "archive"
    unrelated_root.mkdir(parents=True)
    (root / ".git").mkdir()
    for index in range(1_005):
        (unrelated_root / f"unrelated-{index:04d}.md").write_text(
            f"scale marker {index:04d}\n",
            encoding="utf-8",
        )
    session_paths = ("note-1.md", "note-2.md", "note-3.md")
    for path in session_paths:
        (root / path).write_text(f"{path}\n", encoding="utf-8")
    owner = FileNotesSessionOwner()
    binding = owner.select_root(root)
    for path in session_paths:
        assert owner.record_change(binding, SessionChange("modified", path))
    runner = _PathspecRecordingRunner(root)
    git_service = FileNotesGitService(
        owner,
        runner=runner,
        git_executable="git",
        environment={},
    )
    owner.attach_git_service(git_service)
    discovery = await git_service.discover(binding)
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

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        files_tree = workspace.query_one("#file-notes-tree", Tree)
        search_tree = workspace.query_one("#file-notes-search-results", Tree)
        # task-15790: same dataclass migration as the "folder" lookup below
        # -- folders carry `_FolderNodeData(relative_path)` now.
        archive_node = next(
            (
                node
                for node in files_tree.root.children
                if getattr(node.data, "relative_path", None) == "archive"
            ),
            None,
        )
        assert archive_node is not None, (
            "the 'archive' navigator node is missing: "
            f"{[node.data for node in files_tree.root.children]!r}"
        )
        search = workspace.query_one("#file-notes-search", Input)
        search.value = "scale marker 1004"
        await _wait_until(pilot, lambda: search_tree.display, "search mode not shown")
        files_tree.select_node(archive_node)
        await pilot.pause()
        tree_children_before = tuple(node.data for node in files_tree.root.children)
        await _show_manage(workspace, pilot)
        entry = workspace.query_one("#file-notes-session-changes", Button)
        assert str(entry.label) == "Review session changes (3)"

        entry.press()
        await _wait_until(
            pilot,
            lambda: len(workspace._git_panel_widget.rows) == 3,
            "Session Git did not request the three session groups",
        )
        status_calls = tuple(
            call
            for call in runner.calls
            if "status" in tuple(os.fsdecode(argument) for argument in call)
        )
        assert len(status_calls) == 1
        status_argv = status_calls[0]
        boundary = status_argv.index("--")
        assert status_argv[boundary + 1 :] == tuple(
            os.fsencode(path) for path in session_paths
        )
        assert len(workspace._git_panel_widget.rows) == 3
        assert {
            row.group.current_path for row in workspace._git_panel_widget.rows
        } == set(session_paths)
        assert all(
            b"unrelated-" not in os.fsencode(argument) for argument in status_argv
        )

        workspace.query_one("#file-notes-git-back", Button).press()
        await _wait_until(
            pilot,
            lambda: search_tree.display and entry.has_focus,
            "Back did not restore the prior search view",
        )
        assert workspace.query_one("#file-notes-tree", Tree) is files_tree
        assert workspace.query_one("#file-notes-search-results", Tree) is search_tree
        assert search.value == "scale marker 1004"
        assert files_tree.cursor_node is archive_node
        assert tuple(node.data for node in files_tree.root.children) == (
            tree_children_before
        )

    await workspace.shutdown()
    await owner.shutdown_async()
    replica.close()


@pytest.mark.asyncio
async def test_opening_session_git_moves_focus_to_a_visible_ready_control(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.status_release = asyncio.Event()
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        entry = workspace.query_one("#file-notes-session-changes", Button)
        entry.focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: workspace.query_one("#file-notes-git-back", Button).has_focus,
            "first open did not focus the visible Back control",
        )
        assert not entry.display

        git_service.status_release.set()
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.status_calls) == 1
                and len(workspace._git_panel_widget.rows) == 2
            ),
            "initial status did not finish",
        )
        workspace.query_one("#file-notes-git-back", Button).press()
        await pilot.pause()
        entry.focus()
        entry.press()
        rows = workspace.query_one("#file-notes-git-rows", ListView)
        await _wait_until(
            pilot,
            lambda: rows.has_focus,
            "reopen with retained rows did not focus the row list",
        )
        await pilot.press("down")
        assert workspace._git_panel_widget.selected_group_id == 2
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_reopening_cached_status_keeps_mutation_controls_disabled(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.action_release = asyncio.Event()
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        entry = workspace.query_one("#file-notes-session-changes", Button)
        entry.press()
        await _wait_until(
            pilot,
            lambda: len(workspace._git_panel_widget.rows) == 2,
            "initial status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        workspace.query_one("#file-notes-git-stage-selected", Button).press()
        await _wait_until(
            pilot,
            lambda: owner.mutation_active(binding),
            "Stage did not retain the mutation gate",
        )

        try:
            workspace.query_one("#file-notes-git-back", Button).press()
            await _wait_until(
                pilot,
                lambda: workspace._navigator_mode != "git",
                "Back did not hide Session Git",
            )
            entry.press()
            await _wait_until(
                pilot,
                lambda: len(git_service.discovery_calls) >= 2,
                "Session Git did not rediscover on reopen",
            )
            await pilot.pause()

            assert workspace.query_one(
                "#file-notes-git-stage-selected",
                Button,
            ).disabled
            assert workspace.query_one(
                "#file-notes-git-stage-all",
                Button,
            ).disabled
            assert git_service.stage_calls == [(1,)]
        finally:
            git_service.action_release.set()
            await _wait_until(
                pilot,
                lambda: not owner.mutation_active(binding),
                "Stage did not settle during cleanup",
            )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_reopening_cached_status_keeps_controls_disabled_during_refresh(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        entry = workspace.query_one("#file-notes-session-changes", Button)
        entry.press()
        await _wait_until(
            pilot,
            lambda: len(workspace._git_panel_widget.rows) == 2,
            "initial status did not finish",
        )
        git_service.status_release = asyncio.Event()
        workspace.query_one("#file-notes-git-refresh", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 2,
            "retained refresh did not start",
        )

        try:
            workspace.query_one("#file-notes-git-back", Button).press()
            await _wait_until(
                pilot,
                lambda: workspace._navigator_mode != "git",
                "Back did not hide Session Git",
            )
            entry.press()
            await _wait_until(
                pilot,
                lambda: len(git_service.discovery_calls) >= 2,
                "Session Git did not rediscover on reopen",
            )
            await pilot.pause()

            assert workspace.query_one(
                "#file-notes-git-stage-selected",
                Button,
            ).disabled
            assert workspace.query_one(
                "#file-notes-git-stage-all",
                Button,
            ).disabled
            assert len(git_service.status_calls) == 2
        finally:
            git_service.status_release.set()
            await _wait_until(
                pilot,
                lambda: (
                    owner.snapshot(binding).git_status is not None
                    and owner.snapshot(binding).git_status.status_generation >= 2
                ),
                "retained refresh did not settle during cleanup",
            )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_fresh_workspace_attaches_retained_status_before_cached_ready_state(
    tmp_path: Path,
) -> None:
    root, owner, binding, replica, git_service, _first_workspace = _workspace_fixture(
        tmp_path
    )
    changes = owner.snapshot(binding).changes
    await git_service.start_status(binding, changes)
    git_service.status_release = asyncio.Event()
    retained_task = git_service.start_status(binding, changes)
    assert git_service.retained_status(binding) is retained_task
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        session_owner=owner,
        poll_interval=10,
        autosave_delay=10,
    )
    try:
        async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot,
                lambda: workspace.initialized,
                "fresh workspace scan did not finish",
            )
            await _show_manage(workspace, pilot)
            workspace.query_one("#file-notes-session-changes", Button).press()
            await _wait_until(
                pilot,
                lambda: (
                    "Status: CHECKING"
                    in _text(
                        workspace.query_one(
                            "#file-notes-git-status",
                            Static,
                        )
                    )
                ),
                "fresh workspace rendered cached status during retained work",
            )

            _assert_git_mutations_disabled(workspace)
            assert len(git_service.status_calls) == 2

            assert git_service.status_release is not None
            git_service.status_release.set()
            await _wait_until(
                pilot,
                lambda: (
                    owner.snapshot(binding).git_status is not None
                    and owner.snapshot(binding).git_status.status_generation >= 2
                    and len(workspace._git_panel_widget.rows) == 2
                ),
                "fresh workspace did not render the retained status result",
            )
            assert len(git_service.status_calls) == 2
    finally:
        assert git_service.status_release is not None
        git_service.status_release.set()
        await asyncio.shield(retained_task)
        await workspace.shutdown()
        owner.shutdown()
        replica.close()


@pytest.mark.asyncio
async def test_repository_retrust_consumes_rejected_status_before_fresh_refresh(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    original_repository = git_service.repository
    original_release = asyncio.Event()
    git_service.status_release = original_release
    replacement_repository = _repository(
        "/canonical/replacement",
        identity=FileSystemIdentity(3, 4),
    )
    replacement_release = asyncio.Event()
    # task-2850: this test targets the workspace's OWN git-trust state
    # machine (repository re-trust after a rejected in-flight status call),
    # not Library-shell integration -- every sibling retrust/trust test in
    # this file already mounts through ``_WorkspaceHarness`` at its full
    # declared width instead of the full production LibraryScreen. This one
    # used to route through LibraryScreen too, and its literal status text
    # assertions (e.g. "Status: CURRENT · READY") only fit because Files
    # mode bypassed the rail/canvas frame entirely (the bug this task
    # fixes) and got the full screen width. Now that Files mode shares that
    # frame like every other canvas, the narrower navigator pane elides the
    # same status text more aggressively -- exactly as it already would for
    # any other canvas at this shared width. ``_WorkspaceHarness`` gives the
    # workspace its own full 120 columns, matching every sibling test's
    # actual intent (git-trust logic, not shell layout).
    app = _WorkspaceHarness(workspace)

    try:
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot, lambda: workspace.initialized, "scan did not finish"
            )
            await _show_manage(workspace, pilot)
            entry = workspace.query_one("#file-notes-session-changes", Button)
            entry.press()
            await _wait_until(
                pilot,
                lambda: len(git_service.status_calls) == 1,
                "original status did not start",
            )
            rejected_task = git_service._status_task
            assert rejected_task is not None

            assert owner.clear_trust_if_matches(binding, original_repository)
            git_service.repository = replacement_repository
            original_release.set()
            await asyncio.shield(rejected_task)
            await _wait_until(
                pilot,
                lambda: (
                    "Status: UNAVAILABLE"
                    in _text(
                        workspace.query_one(
                            "#file-notes-git-status",
                            Static,
                        )
                    )
                ),
                "rejected status did not clear the checking presentation",
            )
            assert owner.snapshot(binding).git_status is None
            assert workspace._git_panel_widget.rows == ()
            assert not workspace.query_one(
                "#file-notes-git-action-status",
                Static,
            ).display

            workspace.query_one("#file-notes-git-back", Button).press()
            await _wait_until(
                pilot,
                lambda: workspace._navigator_mode != "git",
                "Back did not hide Session Git",
            )
            git_service.status_release = replacement_release
            entry.press()
            await _wait_until(
                pilot,
                lambda: (
                    isinstance(app.screen, SessionGitTrustDialog)
                    and bool(app.screen.query("#confirm-button"))
                ),
                "replacement repository trust prompt did not open",
            )
            app.screen.query_one("#confirm-button", Button).press()
            await _wait_until(
                pilot,
                lambda: len(git_service.status_calls) == 2,
                "replacement trust did not start a fresh status",
            )

            assert owner.snapshot(binding).trusted_repository == replacement_repository
            _assert_git_mutations_disabled(workspace)

            replacement_release.set()
            await _wait_until(
                pilot,
                lambda: (
                    owner.snapshot(binding).git_status is not None
                    and owner.snapshot(binding).git_status.repository
                    == replacement_repository
                    and "Status: CURRENT · READY"
                    in _text(
                        workspace.query_one(
                            "#file-notes-git-status",
                            Static,
                        )
                    )
                ),
                "replacement repository status did not render",
            )
            assert len(git_service.status_calls) == 2
    finally:
        original_release.set()
        replacement_release.set()
        retained_task = git_service._status_task
        if retained_task is not None and not retained_task.done():
            await asyncio.shield(retained_task)
        await workspace.shutdown()
        owner.shutdown()
        replica.close()


@pytest.mark.asyncio
async def test_hidden_action_summary_is_presented_after_reopen(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.action_release = asyncio.Event()
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        entry = workspace.query_one("#file-notes-session-changes", Button)
        entry.press()
        await _wait_until(
            pilot,
            lambda: len(workspace._git_panel_widget.rows) == 2,
            "initial status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        initial_status = owner.snapshot(binding).git_status
        assert initial_status is not None
        workspace.query_one("#file-notes-git-stage-selected", Button).press()
        await _wait_until(
            pilot,
            lambda: owner.mutation_active(binding),
            "Stage did not retain the mutation gate",
        )
        workspace.query_one("#file-notes-git-back", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace._navigator_mode != "git",
            "Back did not hide Session Git",
        )
        git_service.action_release.set()
        await _wait_until(
            pilot,
            lambda: not owner.mutation_active(binding),
            "hidden Stage did not settle",
        )
        assert _text(workspace.query_one("#file-notes-git-status", Static)) == (
            "Status: STALE — Git action finished while Review session changes "
            "was hidden. Open it again to Refresh."
        )
        assert len(git_service.status_calls) == 1

        entry.press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 2,
            "reopen did not refresh the hidden action result",
        )
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_last_action is not None
                and workspace.query_one(
                    "#file-notes-git-action-status",
                    Static,
                ).display
            ),
            "reopen did not present the retained action summary",
        )
        assert workspace._git_last_action is not None
        assert workspace._git_last_action.text == (
            "Last action: STAGED — 1 session note staged; "
            "Chatbook targeted only eligible session paths."
        )
        refreshed_status = owner.snapshot(binding).git_status
        assert refreshed_status is not None
        assert refreshed_status.status_generation > initial_status.status_generation
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_unexpected_action_failure_survives_postflight_refresh(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.action_error = RuntimeError("simulated action failure")
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.status_calls) == 1
                and len(workspace._git_panel_widget.rows) == 2
            ),
            "initial status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        admission = owner.snapshot(binding)

        workspace.query_one("#file-notes-git-stage-selected", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                git_service.stage_calls == [(1,)]
                and len(git_service.status_calls) == 2
                and not owner.mutation_active(binding)
                and "Status: CURRENT · READY"
                in _text(workspace.query_one("#file-notes-git-status", Static))
            ),
            "failed Stage did not settle through its postflight refresh",
        )

        last_action = workspace._git_last_action
        assert last_action is not None
        expected = (
            "Last action: FAILED — Git action failed: simulated action failure. "
            "Inspect the repository index outside Chatbook, then Refresh."
        )
        assert last_action.binding == admission.binding == binding
        assert last_action.repository == admission.trusted_repository
        assert last_action.changes == admission.changes
        assert last_action.text == expected
        action_status = workspace.query_one(
            "#file-notes-git-action-status",
            Static,
        )
        assert action_status.display
        rendered_action = _flat_text(action_status)
        assert rendered_action.startswith("Last action: FAILED")
        assert rendered_action.endswith("outside Chatbook, then Refresh.")
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_hidden_unexpected_action_failure_refreshes_on_reopen(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.action_release = asyncio.Event()
    git_service.action_error = RuntimeError("simulated hidden action failure")
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        entry = workspace.query_one("#file-notes-session-changes", Button)
        entry.press()
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.status_calls) == 1
                and len(workspace._git_panel_widget.rows) == 2
            ),
            "initial status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        initial_status = owner.snapshot(binding).git_status
        assert initial_status is not None

        workspace.query_one("#file-notes-git-stage-selected", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                git_service.stage_calls == [(1,)] and owner.mutation_active(binding)
            ),
            "Stage did not retain the mutation gate",
        )
        workspace.query_one("#file-notes-git-back", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace._navigator_mode != "git" and entry.has_focus,
            "Back did not hide Session Git and restore entry focus",
        )

        git_service.action_release.set()
        await _wait_until(
            pilot,
            lambda: (
                not owner.mutation_active(binding)
                and workspace._git_last_action is not None
            ),
            "hidden Stage failure did not settle",
        )
        await pilot.pause(0.1)
        assert len(git_service.status_calls) == 1
        retained_action = workspace._git_last_action
        assert retained_action is not None
        assert workspace._git_refresh_after_mutation
        assert retained_action.binding == binding
        assert retained_action.repository == git_service.repository
        assert retained_action.changes == owner.snapshot(binding).changes
        assert retained_action.text == (
            "Last action: FAILED — Git action failed: simulated hidden action "
            "failure. Inspect the repository index outside Chatbook, then Refresh."
        )

        entry.press()
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.status_calls) == 2
                and owner.snapshot(binding).git_status is not None
                and owner.snapshot(binding).git_status.status_generation
                > initial_status.status_generation
                and "Status: CURRENT · READY"
                in _text(workspace.query_one("#file-notes-git-status", Static))
            ),
            "reopen did not refresh the hidden action failure",
        )
        await _wait_for_current_git_row_projection(workspace)
        assert not workspace._git_refresh_after_mutation
        git_back = workspace.query_one("#file-notes-git-back", Button)
        git_rows = workspace.query_one("#file-notes-git-rows", ListView)
        await _wait_until(
            pilot,
            lambda: git_back.has_focus or git_rows.has_focus,
            "reopen did not restore focus to the visible Git surface",
        )
        assert workspace._git_last_action == retained_action
        action_status = workspace.query_one(
            "#file-notes-git-action-status",
            Static,
        )
        assert action_status.display
        assert _flat_text(action_status).startswith("Last action: FAILED")
        assert _flat_text(action_status).endswith("outside Chatbook, then Refresh.")
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_session_change_invalidates_last_action_before_refresh(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    release = asyncio.Event()
    try:
        async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot,
                lambda: workspace.initialized,
                "scan did not finish",
            )
            await _open_git_and_stage_one(workspace, git_service, pilot)

            git_service.status_release = release
            try:
                assert owner.record_change(
                    binding,
                    SessionChange("modified", "late.md"),
                )
                workspace._refresh_session_changes()

                last_action = workspace.query_one(
                    "#file-notes-git-action-status",
                    Static,
                )
                assert not last_action.display
                assert _text(last_action) == ""
                assert "Status: STALE" in _text(
                    workspace.query_one("#file-notes-git-status", Static)
                )
            finally:
                scheduled_refresh = workspace._git_refresh_timer
                if scheduled_refresh is not None:
                    scheduled_refresh.stop()
                    workspace._git_refresh_timer = None
                release.set()
                await pilot.pause()
                status_worker = workspace._git_status_worker
                if status_worker is not None:
                    await status_worker.wait()
                await _wait_for_current_git_row_projection(workspace)
    finally:
        await workspace.shutdown()
        owner.shutdown()
        replica.close()


@pytest.mark.asyncio
async def test_selected_root_change_clears_rows_and_last_action(
    tmp_path: Path,
) -> None:
    root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    replacement = tmp_path / "replacement-notes"
    replacement.mkdir()
    (replacement / "new-root.md").write_text("replacement", encoding="utf-8")
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_git_and_stage_one(workspace, git_service, pilot)

        retained_rows = workspace._git_panel_widget.rows
        retained_selection = workspace._git_panel_widget.selected_group_id
        retained_action = workspace._git_last_action
        assert await workspace.set_root(root, persist=False)
        assert workspace._git_panel_widget.rows == retained_rows
        assert workspace._git_panel_widget.selected_group_id == retained_selection
        assert workspace._git_last_action == retained_action

        assert await workspace.set_root(replacement, persist=False)

        assert workspace._git_panel_widget.rows == ()
        assert workspace._git_panel_widget.selected_group_id is None
        assert not workspace.query_one(
            "#file-notes-git-action-status",
            Static,
        ).display
        assert workspace._git_last_action is None
        await _wait_for_current_git_row_projection(workspace)
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_repository_retrust_clears_old_rows_and_action_before_prompt(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    original_repository = git_service.repository
    replacement_repository = _repository(
        "/canonical/retrusted",
        identity=FileSystemIdentity(7, 8),
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        entry = workspace.query_one("#file-notes-session-changes", Button)
        await _open_git_and_stage_one(workspace, git_service, pilot)

        assert owner.clear_trust_if_matches(binding, original_repository)
        git_service.repository = replacement_repository
        workspace.query_one("#file-notes-git-back", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace._navigator_mode != "git",
            "Back did not hide Session Git",
        )
        entry.press()
        await _wait_until(
            pilot,
            lambda: isinstance(workspace.app.screen, SessionGitTrustDialog),
            "replacement repository prompt did not open",
        )

        assert workspace._git_panel_widget.rows == ()
        assert workspace._git_panel_widget.selected_group_id is None
        assert not workspace.query_one(
            "#file-notes-git-action-status",
            Static,
        ).display
        assert workspace._git_last_action is None
        await _wait_for_current_git_row_projection(workspace)
        await pilot.press("escape")
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_refresh_failure_keeps_stale_error_separate_from_last_action(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_git_and_stage_one(workspace, git_service, pilot)
        last_action = _flat_text(
            workspace.query_one("#file-notes-git-action-status", Static)
        )

        release = asyncio.Event()
        git_service.status_release = release
        git_service.status_error = RuntimeError("simulated status failure")
        try:
            workspace._start_git_refresh()
            assert len(git_service.status_calls) == 3
            assert len(workspace._git_panel_widget.rows) == 2
            _assert_git_mutations_disabled(workspace)
        finally:
            release.set()
        await _wait_until(
            pilot,
            lambda: (
                "Status: STALE · ERROR"
                in _text(workspace.query_one("#file-notes-git-status", Static))
            ),
            "refresh failure did not render separately",
        )

        assert (
            _flat_text(workspace.query_one("#file-notes-git-action-status", Static))
            == last_action
        )
        assert len(workspace._git_panel_widget.rows) == 2
        _assert_git_mutations_disabled(workspace)
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_remount_rehydrates_status_that_finished_while_unmounted(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.status_release = asyncio.Event()
    app = _RemountWorkspaceHarness(workspace)
    async with app.run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "retained status did not start",
        )
        assert "Status: CHECKING" in _text(
            workspace.query_one("#file-notes-git-status", Static)
        )

        host = app.query_one("#remount-workspace-host", Vertical)
        await host.remove_children()
        await _wait_until(
            pilot,
            lambda: not workspace._active and not tuple(host.children),
            "workspace did not unmount",
        )
        git_service.status_release.set()
        await _wait_until(
            pilot,
            lambda: owner.snapshot(binding).git_status is not None,
            "service did not publish status while unmounted",
        )
        await host.mount(workspace)
        await _wait_until(
            pilot,
            lambda: workspace.is_mounted and workspace._active,
            "workspace did not remount",
        )
        await pilot.pause()

        assert len(workspace._git_panel_widget.rows) == 2
        assert "Status: CURRENT · READY" in _text(
            workspace.query_one("#file-notes-git-status", Static)
        )
        assert len(git_service.status_calls) == 1
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_workspace_trust_decline_runs_no_status_and_retry_revalidates(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path,
        trusted=False,
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: isinstance(workspace.app.screen, SessionGitTrustDialog),
            "initial trust dialog did not open",
        )
        await pilot.press("escape")
        await pilot.pause()
        assert git_service.status_calls == []
        panel = workspace.query_one(
            "#file-notes-git-panel",
            LibraryFileNotesGitPanel,
        )
        assert panel.display
        assert panel.query_one("#file-notes-git-trust", Button).display
        assert owner.snapshot(binding).trusted_repository is None

        panel.query_one("#file-notes-git-trust", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                isinstance(workspace.app.screen, SessionGitTrustDialog)
                and bool(list(workspace.app.screen.query("#cancel-button")))
            ),
            "cancel retry did not reopen the prompt",
        )
        workspace.app.screen.query_one("#cancel-button", Button).press()
        await pilot.pause()
        assert git_service.status_calls == []

        panel.query_one("#file-notes-git-trust", Button).press()
        await _wait_until(
            pilot,
            lambda: isinstance(workspace.app.screen, SessionGitTrustDialog),
            "close retry did not reopen the prompt",
        )
        workspace.app.pop_screen()
        await pilot.pause()
        assert git_service.status_calls == []

        panel.query_one("#file-notes-git-trust", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                isinstance(workspace.app.screen, SessionGitTrustDialog)
                and bool(list(workspace.app.screen.query("#confirm-button")))
            ),
            "trust retry did not reopen the prompt",
        )
        workspace.app.screen.query_one("#confirm-button", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "accepted trust did not start status",
        )
        assert git_service.revalidate_calls == [(binding, git_service.repository)]
        assert owner.snapshot(binding).trusted_repository == git_service.repository
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_hidden_session_mutation_marks_stale_without_status_until_reopen(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "initial status did not finish",
        )
        workspace.query_one("#file-notes-git-back", Button).press()
        await pilot.pause()
        assert owner.record_change(binding, SessionChange("modified", "late.md"))
        workspace._refresh_session_changes()
        await pilot.pause(0.1)
        assert len(git_service.status_calls) == 1
        assert owner.snapshot(binding).git_status is None

        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 2,
            "reopening stale Session Git did not refresh",
        )
        assert git_service.status_calls[-1][-1].change.relative_path == "late.md"
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_stage_flushes_then_gate_keeps_editor_back_and_one_latest_refresh(
    tmp_path: Path,
) -> None:
    root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        editor.select_all()
        editor.replace(
            "saved before stage", editor.selection.start, editor.selection.end
        )
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "initial status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        git_service.action_release = asyncio.Event()
        workspace.query_one("#file-notes-git-stage-selected", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                git_service.stage_calls == [(1,)] and owner.mutation_active(binding)
            ),
            "Stage did not flush and acquire the mutation gate",
        )
        assert (root / "folder" / "one.md").read_text(encoding="utf-8") == (
            "saved before stage"
        )
        assert not editor.read_only
        editor.focus()
        await pilot.press("x")
        assert not workspace.query_one("#file-notes-git-back", Button).disabled
        assert workspace.query_one("#file-notes-new", Button).disabled
        assert workspace.query_one("#file-notes-move", Button).disabled
        # task-15790: dca0594a5 (quiet focus and distill file actions) added
        # Protect to the structurally-gated set, so during an unsaved edit it
        # is disabled exactly like Move/New above -- the old exemption is the
        # stale premise here.
        assert workspace.query_one("#file-notes-protect", Button).disabled
        assert not await workspace.flush_pending_work()

        assert owner.record_change(binding, SessionChange("modified", "latest.md"))
        workspace._refresh_session_changes()
        workspace.query_one("#file-notes-git-refresh", Button).press()
        workspace._refresh_session_changes()
        await pilot.pause(0.1)
        assert len(git_service.status_calls) == 1

        git_service.action_release.set()
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.status_calls) == 2
                and not owner.mutation_active(binding)
            ),
            "postflight did not perform exactly one latest visible refresh",
        )
        await pilot.pause(0.1)
        assert len(git_service.status_calls) == 2
        assert git_service.status_calls[-1][-1].change.relative_path == "latest.md"
        assert not workspace.query_one(
            "#file-notes-git-action-status",
            Static,
        ).display
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_stage_all_summary_counts_the_complete_displayed_snapshot(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.rows = (
        _row("unstaged", group_id=1, stage_action="stage"),
        _row("unstaged", group_id=2, stage_action="stage"),
        _row("owned", group_id=3, unstage_eligible=True),
        _row("clean", group_id=4),
        _row("conflict", group_id=5, disabled_reason="conflict"),
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "initial status did not finish",
        )

        await _wait_for_current_git_row_projection(workspace)
        workspace.query_one("#file-notes-git-bulk-toggle", Button).press()
        await pilot.pause()
        workspace.query_one("#file-notes-git-stage-all", Button).press()
        for _ in range(_ASYNC_POLL_ATTEMPTS):
            if (
                git_service.stage_calls == [(1, 2)]
                and len(git_service.status_calls) == 2
            ):
                break
            await asyncio.sleep(_ASYNC_POLL_INTERVAL_SECONDS)
        else:
            raise AssertionError("Stage All did not settle and refresh")

        assert workspace._git_last_action is not None
        assert workspace._git_last_action.text == (
            "Last action: STAGED — 2 session notes staged; "
            "Chatbook targeted only eligible session paths. "
            "Counts: already staged 1; clean 1; blocked 1."
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_unstage_all_summary_counts_the_complete_displayed_snapshot(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.rows = (
        _row("owned", group_id=1, unstage_eligible=True),
        _row("owned", group_id=2, unstage_eligible=True),
        _row("unstaged", group_id=3, stage_action="stage"),
        _row("clean", group_id=4),
        _row("conflict", group_id=5, disabled_reason="conflict"),
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "initial status did not finish",
        )

        await _wait_for_current_git_row_projection(workspace)
        workspace.query_one("#file-notes-git-bulk-toggle", Button).press()
        await pilot.pause()
        workspace.query_one("#file-notes-git-unstage-all", Button).press()
        for _ in range(_ASYNC_POLL_ATTEMPTS):
            if (
                git_service.unstage_calls == [(1, 2)]
                and len(git_service.status_calls) == 2
            ):
                break
            await asyncio.sleep(_ASYNC_POLL_INTERVAL_SECONDS)
        else:
            raise AssertionError("Unstage All did not settle and refresh")

        assert workspace._git_last_action is not None
        assert workspace._git_last_action.text == (
            "Last action: UNSTAGED — 2 session notes unstaged; "
            "Chatbook restored only its owned session entries. "
            "Counts: skipped 1; clean 1; blocked 1."
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


def test_action_summary_contract_matrix(tmp_path: Path) -> None:
    _root, owner, binding, replica, _git_service, workspace = _workspace_fixture(
        tmp_path
    )
    try:
        assert owner.record_change(
            binding,
            SessionChange(
                "moved",
                "folder/one.md",
                "folder/moved.md",
            ),
        )
        action_key = workspace._capture_git_action_key(binding)
        assert action_key is not None
        moved_group = next(
            group
            for group in coalesce_session_changes(action_key.changes)
            if group.latest_action == "moved"
        )
        assert set(moved_group.endpoints) == {
            "folder/one.md",
            "folder/moved.md",
        }
        assert len(moved_group.endpoints) == 2
        stage_context = workspace._git_action_summary_context(
            "stage",
            (1,),
            bulk=False,
        )
        unstage_context = workspace._git_action_summary_context(
            "unstage",
            (1,),
            bulk=False,
        )
        cases = (
            (
                GitActionResult(
                    "stage",
                    "success",
                    (moved_group.group_id,),
                    staged_group_ids=(moved_group.group_id,),
                ),
                stage_context,
                "1 session note staged; Chatbook targeted only eligible session paths.",
            ),
            (
                GitActionResult(
                    "stage",
                    "success",
                    (1, 2),
                    staged_group_ids=(1, 2),
                ),
                stage_context,
                "2 session notes staged; "
                "Chatbook targeted only eligible session paths.",
            ),
            (
                GitActionResult(
                    "unstage",
                    "success",
                    (1,),
                    unstaged_group_ids=(1,),
                ),
                unstage_context,
                "1 session note unstaged; "
                "Chatbook restored only its owned session entry.",
            ),
            (
                GitActionResult(
                    "unstage",
                    "success",
                    (1, 2),
                    unstaged_group_ids=(1, 2),
                ),
                unstage_context,
                "2 session notes unstaged; "
                "Chatbook restored only its owned session entries.",
            ),
            (
                GitActionResult(
                    "unstage",
                    "success",
                    (1,),
                    clean_group_ids=(1,),
                    blocked_group_ids=(2,),
                    message="Nothing required an index update",
                ),
                unstage_context,
                "No session notes unstaged. Nothing required an index update. "
                "Counts: clean 1; blocked 1. "
                "Review current eligibility, then Refresh.",
            ),
            (
                GitActionResult(
                    "stage",
                    "blocked",
                    (1,),
                    clean_group_ids=(2,),
                    blocked_group_ids=(1,),
                    message="Service supplied detail",
                ),
                stage_context,
                "Service supplied detail. Counts: clean 1; blocked 1. "
                "Resolve the reported Git state outside Chatbook, then Refresh.",
            ),
            (
                GitActionResult(
                    "stage",
                    "blocked",
                    (1,),
                    clean_group_ids=(1,),
                ),
                stage_context,
                "Counts: clean 1. No eligible note changes remain; Refresh status.",
            ),
            (
                GitActionResult("stage", "stale", (1,)),
                stage_context,
                "Stage status became stale. "
                "Review the changed repository or session state, then Refresh.",
            ),
            (
                GitActionResult("stage", "error", (1,)),
                stage_context,
                "Stage failed. "
                "Fix the reported Git error outside Chatbook, then Refresh.",
            ),
            (
                GitActionResult(
                    "stage",
                    "uncertain",
                    (1,),
                    blocked_group_ids=(1,),
                    message="Git Stage outcome is uncertain",
                ),
                stage_context,
                "Git Stage outcome is uncertain. Counts: blocked 1. "
                "Inspect the repository index outside Chatbook, then Refresh.",
            ),
        )
        for result, context, expected in cases:
            assert (
                workspace._git_action_summary(
                    result,
                    context,
                    action_key,
                )
                == expected
            )

        assert owner.record_change(
            binding,
            SessionChange("modified", "late.md"),
        )
        assert (
            workspace._git_action_summary(
                cases[0][0],
                stage_context,
                action_key,
            )
            is None
        )
    finally:
        owner.shutdown()
        replica.close()


@pytest.mark.parametrize(
    ("discovery", "expected_status", "visible_recovery"),
    [
        (
            DiscoveryResult(
                "unavailable",
                message="Git is not installed",
            ),
            "Status: UNAVAILABLE — Git is not installed. Install or restore "
            "Git, then open Review session changes again.",
            "Install or restore Git, then open Review session changes again.",
        ),
        (
            DiscoveryResult(
                "not_repository",
                message="Selected File Notes root is not in a Git worktree",
            ),
            "Status: UNAVAILABLE — This notes folder is not in a Git "
            "worktree. Notes remain fully usable.",
            "Notes remain fully usable.",
        ),
    ],
    ids=("git-unavailable", "not-repository"),
)
@pytest.mark.asyncio
async def test_unavailable_discovery_exposes_no_trust_or_mutation_action(
    tmp_path: Path,
    discovery: DiscoveryResult,
    expected_status: str,
    visible_recovery: str,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path,
        trusted=False,
    )
    git_service.discovery_result = discovery
    async with _WorkspaceHarness(workspace).run_test(size=(220, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        panel = workspace.query_one(
            "#file-notes-git-panel",
            LibraryFileNotesGitPanel,
        )
        await _wait_until(
            pilot,
            lambda: (
                visible_recovery
                in _flat_text(panel.query_one("#file-notes-git-status", Static))
            ),
            "Git discovery recovery was not visibly rendered",
        )
        assert panel._current_status_text == expected_status
        visible_actions = {
            button.id
            for button in panel.query(Button)
            if _is_effectively_displayed(button)
        }
        assert visible_actions == {"file-notes-git-back"}
        assert git_service.status_calls == []
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_hidden_postflight_starts_no_status_and_transition_wins_admission(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "initial status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        transition = owner.try_acquire_transition(binding, "path")
        assert transition is not None
        workspace.query_one("#file-notes-git-stage-selected", Button).press()
        await pilot.pause(0.1)
        assert git_service.stage_calls == []
        transition.release()

        git_service.action_release = asyncio.Event()
        workspace.query_one("#file-notes-git-stage-selected", Button).press()
        await _wait_until(
            pilot,
            lambda: owner.mutation_active(binding),
            "Stage mutation did not start",
        )
        workspace.query_one("#file-notes-git-back", Button).press()
        await pilot.pause()
        git_service.action_release.set()
        await _wait_until(
            pilot,
            lambda: not owner.mutation_active(binding),
            "hidden mutation did not settle",
        )
        await pilot.pause(0.1)
        assert len(git_service.status_calls) == 1
        assert owner.snapshot(binding).git_status is None
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_identity_change_after_trust_runs_no_status(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path,
        trusted=False,
    )
    git_service.revalidate_result = False
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: isinstance(workspace.app.screen, SessionGitTrustDialog),
            "trust dialog did not open",
        )
        await _wait_until(
            pilot,
            lambda: bool(list(workspace.app.screen.query("#confirm-button"))),
            "trust dialog controls did not mount",
        )
        workspace.app.screen.query_one("#confirm-button", Button).press()
        await pilot.pause(0.1)
        assert git_service.status_calls == []
        assert owner.snapshot(binding).trusted_repository is None
        assert (
            workspace._git_panel_widget._current_status_text
            == "Status: TRUST REQUIRED — Repository identity changed; "
            "retry Trust and check status."
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_unstage_selected_reports_counts_and_refreshes_once(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.rows = (_row("owned", group_id=1, unstage_eligible=True),)
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "initial status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        workspace.query_one("#file-notes-git-unstage-selected", Button).press()
        for _ in range(_ASYNC_POLL_ATTEMPTS):
            if (
                git_service.unstage_calls == [(1,)]
                and len(git_service.status_calls) == 2
            ):
                break
            await asyncio.sleep(_ASYNC_POLL_INTERVAL_SECONDS)
        else:
            raise AssertionError("Unstage did not settle and refresh once")
        assert workspace._git_last_action is not None
        assert workspace._git_last_action.text == (
            "Last action: UNSTAGED — 1 session note unstaged; "
            "Chatbook restored only its owned session entry."
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_back_during_status_and_file_poll_start_no_extra_git_work(
    tmp_path: Path,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.status_release = asyncio.Event()
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "delayed status did not start",
        )
        workspace.query_one("#file-notes-git-back", Button).press()
        await pilot.pause()
        assert workspace.query_one("#file-notes-session-changes", Button).has_focus
        assert owner.snapshot(binding).git_status is None
        git_service.status_release.set()
        await _wait_until(
            pilot,
            lambda: owner.snapshot(binding).git_status is not None,
            "retained hidden status did not finish into the owner",
        )
        workspace._start_poll()
        await _wait_until(
            pilot,
            lambda: (
                workspace._poll_worker is not None
                and workspace._poll_worker.is_finished
            ),
            "File Notes poll did not settle",
        )
        assert len(git_service.status_calls) == 1
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_mutation_blocks_root_and_path_while_path_lease_blocks_mutation(
    tmp_path: Path,
) -> None:
    root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("two.md")
        await _show_manage(workspace, pilot)
        delete_button = workspace.query_one("#file-notes-delete", Button)
        delete_button.press()
        await _wait_until(
            pilot,
            lambda: workspace._delete_confirmation_path == "two.md",
            "delete did not enter its confirmed state",
        )
        with workspace._hold_path_transition() as transition:
            assert transition is not None
            assert owner.try_acquire_mutation(binding) is None

        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "initial status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        git_service.action_release = asyncio.Event()
        workspace.query_one("#file-notes-git-stage-selected", Button).press()
        await _wait_until(
            pilot,
            lambda: owner.mutation_active(binding),
            "mutation did not start",
        )
        assert not await workspace.set_root(replacement, persist=False)
        assert workspace.root == root.resolve()
        assert (
            _text(workspace.query_one("#file-notes-action-status", Static))
            == "Git operation in progress; structural actions are busy."
        )

        workspace._set_action_status("")
        await workspace._delete_file(Button.Pressed(delete_button))
        assert (root / "two.md").exists()
        assert workspace._opened is not None
        assert workspace._opened.relative_path == "two.md"
        assert (
            _text(workspace.query_one("#file-notes-action-status", Static))
            == "Git operation in progress; structural actions are busy."
        )

        workspace._set_action_status("")
        assert not await workspace.open_path("two.md")
        assert (
            _text(workspace.query_one("#file-notes-action-status", Static))
            == "Git operation in progress; structural actions are busy."
        )
        assert workspace.query_one("#file-notes-choose-root", Button).disabled
        assert workspace.query_one("#file-notes-save-copy", Button).disabled
        git_service.action_release.set()
        await _wait_until(
            pilot,
            lambda: not owner.mutation_active(binding),
            "mutation did not settle",
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_stage_rechecks_transition_admission_after_flush_await(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _root, owner, binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "initial status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        lease = None

        async def flush_then_transition() -> bool:
            nonlocal lease
            await asyncio.sleep(0)
            lease = owner.try_acquire_transition(binding, "path")
            assert lease is not None
            return True

        monkeypatch.setattr(workspace, "flush_pending_work", flush_then_transition)
        workspace.query_one("#file-notes-git-stage-selected", Button).press()
        await pilot.pause(0.1)
        assert git_service.stage_calls == []
        assert (
            workspace._git_panel_widget._current_status_text
            == "Status: CURRENT · BLOCKED — Stage could not start: "
            "mutation refused. Finish the active File Notes action, then "
            "Refresh."
        )
        assert not workspace.query_one(
            "#file-notes-git-action-status",
            Static,
        ).display
        assert lease is not None
        lease.release()
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_stage_draft_conflict_names_save_and_editor_recovery(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "initial status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        workspace._set_save_state("conflict", "file changed on disk")
        workspace.query_one("#file-notes-git-stage-selected", Button).press()
        # The press reaches the workspace through two messages; wait for its
        # refusal rather than one pause (TASK-38693).
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_panel_widget._current_status_text
                == (
                    "Status: CURRENT · BLOCKED — Save conflict must be resolved "
                    "before staging. Return to the editor."
                )
            ),
            "Stage did not report the save conflict",
        )
        assert git_service.stage_calls == []
        assert not workspace.query_one(
            "#file-notes-git-action-status",
            Static,
        ).display
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_narrow_git_navigation_retains_editor_search_tree_and_row_selection(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(70, 35)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        editor.cursor_location = (0, 3)
        editor.selection = editor.selection.__class__((0, 1), (0, 5))
        body = editor.text
        cursor = editor.cursor_location
        selection = editor.selection
        workspace.query_one("#file-notes-back", Button).press()
        await pilot.pause()
        search = workspace.query_one("#file-notes-search", Input)
        search.value = "needle"
        await pilot.pause()
        tree = workspace.query_one("#file-notes-tree", Tree)
        # task-15790: folders now carry `_FolderNodeData(relative_path)` (a
        # frozen dataclass), not the old ("folder", value) tuple -- leaves
        # kept tuples, so the tuple lookup silently matched NOTHING and
        # `next()` with no default converted "node missing" into an opaque
        # StopIteration -> RuntimeError. Match on the dataclass field, and
        # fail with a message when the node is genuinely absent.
        folder = next(
            (
                node
                for node in tree.root.children
                if getattr(node.data, "relative_path", None) == "folder"
            ),
            None,
        )
        assert folder is not None, (
            "the 'folder' navigator node is missing: "
            f"{[node.data for node in tree.root.children]!r}"
        )
        folder.expand()
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "Session Git did not refresh",
        )
        await _wait_for_current_git_row_projection(workspace)
        panel = workspace.query_one(
            "#file-notes-git-panel",
            LibraryFileNotesGitPanel,
        )
        panel.query_one("#file-notes-git-rows", ListView).index = 1
        await _wait_until(
            pilot,
            lambda: panel.selected_group_id == 2,
            "second Git row selection did not settle",
        )
        panel.query_one("#file-notes-git-back", Button).press()
        await pilot.pause()

        assert workspace.query_one("#file-notes-editor", TextArea) is editor
        assert editor.text == body
        assert editor.cursor_location == cursor
        assert editor.selection == selection
        assert search.value == "needle"
        assert folder.is_expanded
        assert panel.selected_group_id == 2
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_40x20_prepare_scrolls_actions_below_a_long_linked_root(
    tmp_path: Path,
) -> None:
    nested = (
        tmp_path
        / "management-notes-with-a-realistically-long-root"
        / "projects-and-study"
    )
    root, owner, _binding, replica, git_service, workspace = _workspace_fixture(nested)
    workspace.styles.height = 14

    # task-2850: this test targets the WORKSPACE's own narrow-layout
    # rendering (elided root status, single-line row heights, keyboard
    # scrolling within its Git list surface) -- a property of the widget
    # itself, not of Library's shell. It used to route through the full
    # production LibraryScreen, which only tolerated 40 total columns
    # because Files mode bypassed the rail/canvas frame entirely (the bug
    # this task fixes). Now that Files mode shares that frame like every
    # other canvas, 40 columns is too narrow for the frame's own rail
    # (min-width 24) + canvas (min-width 40) split -- exactly as it already
    # is for every other Library canvas, none of which are tested that
    # narrow through the full shell either. ``_WorkspaceHarness`` (used by
    # this test's siblings, e.g. ``test_40x20_actionless_prepare_surface_is_
    # keyboard_scrollable``) mounts the workspace alone at its full 40
    # columns, which is what this test actually needs.
    async with _WorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        root_row = workspace.query_one("#file-notes-root-row")
        root_status = workspace.query_one("#file-notes-root-status", Static)
        full_status = f"Linked — {root.resolve()}"
        # TASK-36513: the 18 cells left at 40 columns drop "Local folder:"
        # and keep the state word and folder name whole; the exact path
        # stays in the tooltip and Details.
        compact_status = f"Linked · {root.name}"
        await _wait_until(
            pilot,
            lambda: (
                _text(root_status) == compact_status
                and str(root_status.tooltip) == full_status
            ),
            "linked-root summary did not settle to compact rendered text",
        )
        assert root_row.region.height == 1
        assert root_status.region.height == 1
        assert _text(root_status) == compact_status
        assert str(root_status.tooltip) == full_status
        details = workspace.query_one("#file-notes-root-details", Button)
        assert details.display
        workspace_screen = pilot.app.screen
        details.focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: bool(pilot.app.screen.query("#file-notes-root-details-text")),
            "Keyboard root-details disclosure did not open",
        )
        assert (
            pilot.app.screen.query_one(
                "#file-notes-root-details-text",
                TextArea,
            ).text
            == full_status
        )
        await pilot.press("escape")
        await _wait_until(
            pilot,
            lambda: pilot.app.screen is workspace_screen,
            "Root-details disclosure did not close",
        )

        await _show_manage(workspace, pilot)
        entry = workspace.query_one("#file-notes-session-changes", Button)
        entry.focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.status_calls) == 1
                and len(workspace._git_panel_widget.rows) == 2
            ),
            "Prepare session did not render current rows",
        )
        await _wait_for_current_git_row_projection(workspace)

        panel = workspace._git_panel_widget
        list_surface = panel.query_one(
            "#file-notes-git-list-surface",
            VerticalScroll,
        )
        assert list_surface.can_focus
        bulk_toggle = panel.query_one("#file-notes-git-bulk-toggle", Button)
        for _ in range(20):
            if bulk_toggle.has_focus:
                break
            await pilot.press("tab")
        assert bulk_toggle.has_focus
        await pilot.press("enter")
        await pilot.pause()
        stage_all = panel.query_one("#file-notes-git-stage-all", Button)
        for _ in range(20):
            if stage_all.has_focus:
                break
            await pilot.press("tab")
        assert stage_all.has_focus
        assert list_surface.content_region.contains_region(stage_all.region)
        assert cell_len(str(stage_all.label)) <= stage_all.content_region.width

        git_service.rows = (
            _row("owned", group_id=1, unstage_eligible=True),
            _row("owned", group_id=2, unstage_eligible=True),
        )
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                git_service.stage_calls == [(1, 2)]
                and len(git_service.status_calls) == 2
            ),
            "Keyboard activation did not stage the eligible session notes",
        )

        async def focus_action(selector: str) -> Button:
            button = panel.query_one(selector, Button)
            for _ in range(30):
                if button.has_focus:
                    break
                await pilot.press("tab")
            assert button.has_focus
            assert list_surface.content_region.contains_region(button.region)
            return button

        async def ensure_bulk_actions_open() -> None:
            if panel.query_one("#file-notes-git-bulk-actions").display:
                return
            await focus_action("#file-notes-git-bulk-toggle")
            await pilot.press("enter")
            await pilot.pause()

        await focus_action("#file-notes-git-unstage-selected")
        await ensure_bulk_actions_open()
        await focus_action("#file-notes-git-unstage-all")
        await focus_action("#file-notes-git-commit-staged")

        git_service.rows = (
            _row("unstaged", group_id=1, stage_action="stage"),
            _row("unstaged", group_id=2, stage_action="stage"),
        )
        await focus_action("#file-notes-git-unstage-all")
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                git_service.unstage_calls == [(1, 2)]
                and len(git_service.status_calls) == 3
            ),
            "Keyboard activation did not unstage the session notes",
        )

        git_service.rows = (
            _row("owned", group_id=1, unstage_eligible=True),
            _row("owned", group_id=2, unstage_eligible=True),
        )
        await ensure_bulk_actions_open()
        await focus_action("#file-notes-git-stage-all")
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                git_service.stage_calls == [(1, 2), (1, 2)]
                and len(git_service.status_calls) == 4
            ),
            "Keyboard activation did not restage the session notes",
        )

        await focus_action("#file-notes-git-commit-staged")
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: panel.commit_phase == "form",
            "Keyboard activation did not open the guarded commit form",
        )

    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_40x20_actionless_prepare_surface_is_keyboard_scrollable(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    git_service.rows = ()
    workspace.styles.height = 14

    async with _WorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        entry = workspace.query_one("#file-notes-session-changes", Button)
        entry.focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.status_calls) == 1
                and not workspace._git_panel_widget.rows
            ),
            "Actionless Prepare state did not render",
        )

        panel = workspace._git_panel_widget
        list_surface = panel.query_one(
            "#file-notes-git-list-surface",
            VerticalScroll,
        )
        assert list_surface.can_focus
        await pilot.press("shift+tab")
        assert list_surface.has_focus

        await pilot.press("end")
        await pilot.pause()
        commit_zero = panel.query_one("#file-notes-git-commit-zero", Static)
        assert list_surface.scroll_y > 0
        assert list_surface.content_region.contains_region(commit_zero.region)

    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_review_session_entry_explains_scope_and_keeps_recovery_copy_complete(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    workspace.styles.height = 14

    async with _WorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _show_manage(workspace, pilot)
        entry = workspace.query_one("#file-notes-session-changes", Button)
        assert str(entry.label) == "Review session changes (2)"
        entry.press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "Review session changes did not request current status",
        )

        panel = workspace._git_panel_widget
        assert _text(panel.query_one("#file-notes-git-title", Static)) == (
            "Review session changes"
        )
        assert _text(panel.query_one("#file-notes-git-scope", Static)) == (
            "Review and commit only notes changed during this Chatbook session."
        )

        recovery = (
            "Status: CURRENT · BLOCKED: The local note changed before staging. "
            "Return to the editor, finish saving to the local folder, then Refresh."
        )
        panel.set_current_status(recovery, complete=True)
        await pilot.pause()
        status = panel.query_one("#file-notes-git-status", Static)
        assert _text(status) == recovery
        assert status.has_class("-complete-copy")
        assert status.content_region.height >= 3

    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_wide_prepare_session_quiets_and_restores_editor_toolbars_without_remount(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(150, 42)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        editor.cursor_location = (0, 3)
        editor.selection = editor.selection.__class__((0, 1), (0, 5))
        await _show_manage(workspace, pilot)
        file_toolbar = workspace.query_one("#file-notes-file-actions")
        maintenance_toolbar = workspace.query_one("#file-notes-maintenance-actions")
        toolbars = (file_toolbar, maintenance_toolbar)
        assert file_toolbar.display
        assert not maintenance_toolbar.display

        entry = workspace.query_one("#file-notes-session-changes", Button)
        entry.focus()
        await _wait_until(
            pilot,
            lambda: entry.has_focus,
            "Prepare session entry did not receive focus",
        )
        entry.press()
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.status_calls) == 1
                and len(workspace._git_panel_widget.rows) == 2
                and all(not toolbar.display for toolbar in toolbars)
            ),
            "Prepare session did not quiet both editor toolbars",
        )
        await _wait_for_current_git_row_projection(workspace)
        await pilot.pause()
        git_back = workspace.query_one("#file-notes-git-back", Button)
        git_rows = workspace.query_one("#file-notes-git-rows", ListView)
        await _wait_until(
            pilot,
            lambda: git_back.has_focus or git_rows.has_focus,
            "Prepare session focus transfer did not settle",
        )
        assert workspace.query_one("#file-notes-breadcrumb", Static).display
        assert workspace.query_one("#file-notes-save-status", Static).display
        assert workspace.query_one("#file-notes-action-status", Static).display
        assert workspace.query_one("#file-notes-editor", TextArea) is editor
        assert not editor.read_only

        workspace.query_one("#file-notes-git-back", Button).press()
        await _wait_until(
            pilot,
            lambda: file_toolbar.display and not maintenance_toolbar.display,
            "Back did not restore the primary Manage toolbar",
        )
        workspace.query_one("#file-notes-edit", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.work_mode == "edit" and editor.has_focus,
            "Edit did not restore the retained editor focus",
        )
        await pilot.press("x")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "typing beside Prepare session did not retain an editable draft",
        )
        body = editor.text
        cursor = editor.cursor_location
        selection = editor.selection

        assert workspace.query_one("#file-notes-editor", TextArea) is editor
        assert editor.text == body
        assert editor.cursor_location == cursor
        assert editor.selection == selection
        assert workspace.save_state == "dirty"
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_deferred_git_row_focus_does_not_steal_retained_editor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _root, owner, _binding, replica, git_service, workspace = _workspace_fixture(
        tmp_path
    )
    panel = workspace._git_panel_widget
    render_rows = panel._render_rows
    render_started = asyncio.Event()
    release_rows = asyncio.Event()

    async def blocked_render_rows(generation, group_id, rows) -> None:
        render_started.set()
        await release_rows.wait()
        await render_rows(generation, group_id, rows)

    monkeypatch.setattr(panel, "_render_rows", blocked_render_rows)
    try:
        async with _WorkspaceHarness(workspace).run_test(size=(150, 42)) as pilot:
            await _wait_until(
                pilot,
                lambda: workspace.initialized,
                "scan did not finish",
            )
            assert await workspace.open_path("folder/one.md")
            editor = workspace.query_one("#file-notes-editor", TextArea)
            original_body = editor.text
            await _show_manage(workspace, pilot)
            entry = workspace.query_one("#file-notes-session-changes", Button)
            entry.focus()
            await _wait_until(
                pilot,
                lambda: entry.has_focus,
                "Prepare session entry did not receive focus",
            )
            entry.press()
            await _wait_until(
                pilot,
                lambda: (
                    render_started.is_set()
                    and len(git_service.status_calls) == 1
                    and len(panel.rows) == 2
                ),
                "Git row replacement did not enter its pending state",
            )

            workspace.query_one("#file-notes-edit", Button).press()
            await _wait_until(
                pilot,
                lambda: workspace.work_mode == "edit" and editor.has_focus,
                "Edit did not reclaim focus from the pending Git surface",
            )
            workspace._focus_session_git_panel(retries_remaining=1)
            assert not editor.read_only
            release_rows.set()
            await _wait_for_current_git_row_projection(workspace)
            await pilot.pause()

            assert editor.has_focus, repr(workspace.app.focused)
            await pilot.press("x")
            await _wait_until(
                pilot,
                lambda: workspace.save_state == "dirty",
                "typing after the Git focus retry did not retain the draft",
            )
            assert editor.text != original_body
            assert editor.has_focus
    finally:
        release_rows.set()
        await workspace.shutdown()
        owner.shutdown()
        replica.close()


@pytest.mark.asyncio
async def test_narrow_delete_confirmation_keeps_complete_action_labels(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, _git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        await _show_manage(workspace, pilot)
        await pilot.pause()
        await _assert_visible_editor_actions_fit(workspace, pilot)
        delete = workspace.query_one("#file-notes-delete", Button)
        delete.press()
        await _wait_until(
            pilot,
            lambda: workspace._delete_confirmation_path == "folder/one.md",
            "Delete did not enter its confirmation state",
        )
        await _wait_until(
            pilot,
            lambda: workspace.has_class("-stack-editor-actions"),
            "long Delete confirmation did not switch to the fitted grid",
        )

        assert str(delete.label) == "Confirm delete"
        assert delete.has_class("-confirm-delete")
        # task-15790: a85232c37 (improve navigation and delete safety) added a
        # narrower `-single-editor-actions` refinement UNDER the stacked mode;
        # in a single-column toolbar every action spans the one column, so
        # "Confirm delete spans the full width" is span 1 there and span 2 in
        # the two-column stack. The label-fit helper below still guards
        # legibility either way.
        expected_span = 1 if workspace.has_class("-single-editor-actions") else 2
        assert delete.styles.column_span == expected_span
        await _assert_visible_editor_actions_fit(workspace, pilot)

        workspace.query_one("#file-notes-edit", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.work_mode == "edit",
            "Edit mode did not open",
        )
        editor = workspace.query_one("#file-notes-editor", TextArea)
        editor.focus()
        await pilot.press("x")
        await _wait_until(
            pilot,
            lambda: str(delete.label) == "Delete",
            "editing did not leave Delete confirmation",
        )
        await pilot.pause()
        assert not delete.has_class("-confirm-delete")
        await _assert_visible_editor_actions_fit(workspace, pilot)
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_narrow_editor_actions_keep_complete_labels_at_40_by_20(
    tmp_path: Path,
) -> None:
    _root, owner, _binding, replica, _git_service, workspace = _workspace_fixture(
        tmp_path
    )
    async with _WorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        await _show_manage(workspace, pilot)
        await pilot.pause()
        await _assert_visible_editor_actions_fit(workspace, pilot)
        workspace.query_one("#file-notes-maintenance-toggle", Button).press()
        await pilot.pause()
        protect = workspace.query_one("#file-notes-protect", Button)
        assert protect.display
        assert str(protect.label) == "Protect"
        protect.press()
        await _wait_until(
            pilot,
            lambda: str(protect.label) == "Unprotect",
            "Protect did not expose the complete Unprotect label",
        )
        await pilot.pause()
        await _assert_visible_editor_actions_fit(workspace, pilot)
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_guarded_commit_draft_is_exact_binding_scoped_and_survives_cancel(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(
            workspace,
            git_service,
            pilot,
            focus_commit_entry=True,
        )
        commit_entry = workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        )
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        body = workspace.query_one(
            "#file-notes-git-commit-body-input",
            TextArea,
        )
        subject.value = "Retained subject"
        body.load_text("Retained body")
        await pilot.pause()

        workspace.query_one(
            "#file-notes-git-commit-cancel",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "list",
            "commit form did not cancel to the staged list",
        )
        await _wait_until(
            pilot,
            lambda: commit_entry.has_focus,
            "commit cancellation did not restore its exact entry focus",
        )
        workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        ).press()
        await pilot.pause()

        assert subject.value == "Retained subject"
        assert body.text == "Retained body"
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_guarded_commit_rebind_clears_draft_with_visible_explanation(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    replacement = tmp_path / "replacement-notes"
    replacement.mkdir()
    (replacement / "new.md").write_text("replacement\n", encoding="utf-8")
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        subject.value = "Must not cross roots"
        await pilot.pause()

        assert await workspace.set_root(replacement, persist=False)
        await pilot.pause()

        assert workspace._git_panel_widget.commit_phase == "list"
        assert not workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        ).display
        assert "root changed" in workspace._action_detail.lower()
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_guarded_commit_review_uses_immutable_git_change_types(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    projection = CommitReviewProjection(
        branch="refs/heads/feature/session-git",
        old_commit="a" * 40,
        message="Immutable labels\n",
        included_notes=(
            CommitIncludedNote(1, "folder/one.md", "New"),
            CommitIncludedNote(2, "two.md", "Deleted"),
        ),
        author=GitIdentity("Author", "author@example.test"),
        committer=GitIdentity("Committer", "committer@example.test"),
    )
    git_service.review_results.append(
        CommitReviewResult(
            "ready",
            handle=CommitReviewHandle(object()),
            projection=projection,
        )
    )
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        await _review_guarded_commit(
            workspace,
            pilot,
            "Immutable labels",
        )

        review = workspace._commit_review_projection
        assert review is not None
        assert tuple(note.change_type for note in review.included_notes) == (
            "New",
            "Deleted",
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.parametrize("size", [(120, 40), (40, 20)])
@pytest.mark.asyncio
async def test_guarded_commit_success_renders_and_focuses_fresh_owner_status(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    (
        _root,
        owner,
        binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.commit_outcomes.append(
        CommitOutcome(
            "succeeded",
            "Committed 2 session notes; unrelated changes were untouched.",
            commit_object_id="b" * 40,
            committed_note_count=2,
        )
    )
    async with _WorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        if size == (40, 20):
            workspace.query_one("#file-notes-back", Button).press()
            await pilot.pause()
        await _open_guarded_commit_form(workspace, git_service, pilot)
        status_generation = owner.next_status_generation(binding)
        assert status_generation is not None
        git_service.published_commit_status = SessionGitStatus(
            binding_generation=binding.generation,
            status_generation=status_generation,
            state="ready",
            rows=(_row("owned", group_id=2, unstage_eligible=True),),
            repository=git_service.repository,
            head=git_service.head,
        )
        await _review_guarded_commit(
            workspace,
            pilot,
            "Consumed by proven success",
        )
        workspace.query_one(
            "#file-notes-git-commit-confirm",
            Button,
        ).press()
        rows = workspace.query_one("#file-notes-git-rows", ListView)
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_panel_widget.commit_phase == "list"
                and workspace._commit_draft is None
                and tuple(row.group_id for row in workspace._git_panel_widget.rows)
                == (2,)
                and rows.has_focus
            ),
            "success did not render and focus the fresh remaining row",
        )
        assert workspace._action_detail == (
            "Committed 2 session notes; unrelated changes were untouched."
        )
        success_summary = workspace.query_one(
            "#file-notes-git-action-status",
            Static,
        )
        assert success_summary.display
        assert _is_effectively_displayed(success_summary)
        # Wait until the copy matches its fit for the current width (28 or 27
        # cells at 40x20, both middle-elided): the rows' scrollbar can take a
        # cell after the first fit, and the copy is re-fitted soon after
        # (TASK-38693).
        await _wait_until(
            pilot,
            lambda: (
                _text(success_summary)
                == git_panel_module._fit_two_line_copy(
                    workspace._git_panel_widget._last_action_text,
                    success_summary.content_region.width,
                )
            ),
            "success summary was not fitted to its width",
        )
        rendered_summary = _flat_text(success_summary)
        if size == (40, 20):
            # Both fits keep the copy's head and tail and elide its middle.
            assert rendered_summary.startswith("Committed 2 session note")
            assert rendered_summary.endswith("changes untouched.")
        else:
            assert rendered_summary == (
                "Committed 2 session notes; unrelated changes untouched."
            )
        workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "form",
            "fresh one-note commit form did not reopen",
        )
        assert (
            workspace.query_one(
                "#file-notes-git-commit-subject",
                Input,
            ).value
            == ""
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_editor_lease_releases_only_its_exact_token(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        binding,
        replica,
        _git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        assert not editor.read_only

        other = workspace._acquire_editor_read_only(binding)
        commit = workspace._acquire_editor_read_only(binding)
        assert other is not None and commit is not None
        assert editor.read_only

        commit.release()
        assert editor.read_only
        other.release()
        assert not editor.read_only
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_editor_lease_does_not_make_stage_read_only(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.action_release = asyncio.Event()
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.status_calls) == 1,
            "status did not finish",
        )
        await _wait_for_current_git_row_projection(workspace)
        workspace.query_one(
            "#file-notes-git-stage-selected",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: git_service.stage_calls == [(1,)],
            "Stage did not start",
        )

        assert not editor.read_only
        git_service.action_release.set()
        await pilot.pause()
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_operation_review_is_responsive_and_cancels_service_owned_work(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.review_release = asyncio.Event()
    git_service.cancel_cleanup_release = asyncio.Event()
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        await _open_guarded_commit_form(workspace, git_service, pilot)
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        subject.value = "Cancelable retained review"
        await pilot.pause()
        workspace.query_one(
            "#file-notes-git-commit-review",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.review_calls) == 1,
            "commit review did not start",
        )

        assert editor.read_only
        assert workspace._git_panel_widget.commit_phase == "checking"
        await pilot.pause(0.12)
        cancel = workspace.query_one(
            "#file-notes-git-commit-cancel",
            Button,
        )
        cancel.focus()
        await pilot.pause()
        assert cancel.has_focus
        cancel.press()
        await pilot.pause()
        assert editor.read_only
        assert owner.mutation_active(workspace._session_binding)

        git_service.cancel_cleanup_release.set()
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_panel_widget.commit_phase == "list"
                and not owner.mutation_active(workspace._session_binding)
                and not editor.read_only
            ),
            "review cancellation did not settle and release the editor",
        )
        assert git_service.commit_calls == []

        workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        ).press()
        await pilot.pause()
        assert subject.value == "Cancelable retained review"
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.parametrize("settled_state", ["ready", "blocked"])
@pytest.mark.asyncio
async def test_commit_operation_settled_review_cancel_cannot_resurrect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settled_state: str,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.review_release = asyncio.Event()
    if settled_state == "blocked":
        git_service.review_results.append(
            CommitReviewResult(
                "blocked",
                message="The staged review is no longer current.",
            )
        )
    observer_started = asyncio.Event()
    observer_release = asyncio.Event()
    original_observer = workspace._observe_commit_review

    async def gated_observer(
        operation: RetainedCommitOperation,
        key,
        operation_id: int,
    ) -> None:
        observer_started.set()
        await observer_release.wait()
        await original_observer(operation, key, operation_id)

    monkeypatch.setattr(workspace, "_observe_commit_review", gated_observer)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        await _open_guarded_commit_form(workspace, git_service, pilot)
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        subject.value = "Settled review cancellation"
        await pilot.pause()
        workspace.query_one(
            "#file-notes-git-commit-review",
            Button,
        ).press()
        await _wait_until(
            pilot,
            observer_started.is_set,
            "review observer did not reach its deterministic gate",
        )

        git_service.review_release.set()
        operation = git_service.retained_commit_operation(workspace._session_binding)
        assert operation is not None
        result = await operation.wait()
        assert isinstance(result, CommitReviewResult)
        assert result.state == settled_state
        assert workspace._git_panel_widget.commit_phase == "checking"

        workspace.query_one(
            "#file-notes-git-commit-cancel",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_panel_widget.commit_phase == "list"
                and workspace._commit_operation is None
                and not editor.read_only
            ),
            "settled review cancellation did not supersede its observer",
        )
        observer_release.set()
        worker = workspace._git_commit_worker
        if worker is not None:
            await worker.wait()
        await pilot.pause()

        assert workspace._git_panel_widget.commit_phase == "list"
        assert workspace._commit_review_projection is None
        assert workspace._commit_draft is not None
        assert workspace._commit_draft.subject == "Settled review cancellation"
        assert git_service.commit_calls == []
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_operation_cancel_boundary_tracks_exact_child_start(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.confirmation_release = asyncio.Event()
    git_service.cancel_cleanup_release = asyncio.Event()
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        await _open_guarded_commit_form(
            workspace,
            git_service,
            pilot,
            focus_commit_entry=True,
        )
        commit_entry = workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        )
        workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        ).value = "Pre-child cancellation"
        await pilot.pause()
        workspace.query_one(
            "#file-notes-git-commit-review",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "review",
            "review did not render",
        )
        workspace.query_one(
            "#file-notes-git-commit-confirm",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.commit_calls) == 1
                and workspace._git_panel_widget.commit_phase == "confirming"
            ),
            "confirmation did not enter its cancelable phase",
        )
        workspace.query_one(
            "#file-notes-git-commit-cancel",
            Button,
        ).press()
        await pilot.pause()
        assert workspace._git_panel_widget.commit_phase == "confirming"
        assert editor.read_only
        assert owner.mutation_active(binding)

        git_service.cancel_cleanup_release.set()
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_panel_widget.commit_phase == "list"
                and not owner.mutation_active(binding)
                and not editor.read_only
            ),
            "pre-child confirmation cancellation did not settle",
        )
        await _wait_until(
            pilot,
            lambda: commit_entry.has_focus,
            "confirmation cancellation did not restore commit entry focus",
        )
        assert not git_service.commit_started.is_set()
        for worker in (
            workspace._git_commit_child_worker,
            workspace._git_commit_worker,
        ):
            if worker is not None:
                await worker.wait()
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_operation_disables_navigation_after_exact_child_start(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.confirmation_release = asyncio.Event()
    git_service.confirmation_release.set()
    git_service.commit_release = asyncio.Event()
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        await _open_guarded_commit_form(workspace, git_service, pilot)
        workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        ).value = "Post-child ownership"
        await pilot.pause()
        workspace.query_one(
            "#file-notes-git-commit-review",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "review",
            "review did not render",
        )
        workspace.query_one(
            "#file-notes-git-commit-confirm",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "executing",
            "child start did not move the panel to non-cancelable execution",
        )
        assert git_service.cancel_commit(binding) is False
        await pilot.press("escape")
        await pilot.pause()
        assert workspace._git_panel_widget.commit_phase == "executing"

        git_service.commit_release.set()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "result",
            "definite child outcome did not render",
        )
        assert not owner.mutation_active(binding)
        assert not editor.read_only
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_operation_remount_rehydrates_ready_review(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.review_release = asyncio.Event()
    app = _RemountWorkspaceHarness(workspace)
    async with app.run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        ).value = "Review survives remount"
        await pilot.pause()
        workspace.query_one(
            "#file-notes-git-commit-review",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: len(git_service.review_calls) == 1,
            "retained review did not start",
        )

        host = app.query_one("#remount-workspace-host", Vertical)
        await host.remove_children()
        await _wait_until(
            pilot,
            lambda: not workspace._active,
            "workspace did not unmount",
        )
        git_service.review_release.set()
        operation = git_service._commit_operation
        assert operation is not None
        result = await operation.wait()
        assert isinstance(result, CommitReviewResult)
        assert result.state == "ready"

        await host.mount(workspace)
        await _wait_until(
            pilot,
            lambda: (
                workspace._active
                and workspace._git_panel_widget.commit_phase == "review"
            ),
            "ready review did not rehydrate after remount",
        )
        edit = workspace.query_one(
            "#file-notes-git-commit-edit",
            Button,
        )
        await _wait_until(
            pilot,
            lambda: edit.has_focus,
            "rehydrated review did not focus Edit message",
        )
        assert workspace.query_one(
            "#file-notes-editor",
            TextArea,
        ).read_only
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_operation_stale_id_cannot_clear_a_newer_draft(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        subject.value = "Newer draft"
        await pilot.pause()
        key = workspace._active_commit_key()
        assert key is not None

        old_cycle = asyncio.create_task(
            asyncio.sleep(
                0,
                result=CommitOutcome(
                    "succeeded",
                    "Stale success must not clear the draft.",
                ),
            )
        )
        old_operation = RetainedCommitOperation(
            key.binding,
            "commit",
            old_cycle,
        )
        old_id = workspace._begin_commit_operation(
            old_operation,
            "confirming",
        )
        release_new = asyncio.Event()

        async def newer_result() -> CommitOutcome:
            await release_new.wait()
            return CommitOutcome("cancelled", "Newer operation cancelled.")

        new_cycle = asyncio.create_task(newer_result())
        new_operation = RetainedCommitOperation(
            key.binding,
            "commit",
            new_cycle,
        )
        workspace._begin_commit_operation(new_operation, "confirming")

        await workspace._observe_commit_outcome(
            old_operation,
            key,
            old_id,
        )
        assert workspace._commit_draft is not None
        assert workspace._commit_draft.subject == "Newer draft"
        assert workspace._commit_operation is new_operation

        release_new.set()
        await new_operation.wait()
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_operation_observer_exception_does_not_invent_uncertain(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        key = workspace._active_commit_key()
        assert key is not None

        async def fail_observation() -> CommitOutcome:
            raise RuntimeError("retained result unavailable")

        cycle = asyncio.create_task(fail_observation())
        operation = RetainedCommitOperation(
            key.binding,
            "commit",
            cycle,
        )
        operation_id = workspace._begin_commit_operation(
            operation,
            "confirming",
        )

        await workspace._observe_commit_outcome(
            operation,
            key,
            operation_id,
        )

        assert workspace._commit_view_phase == "form"
        assert workspace._commit_result_projection is None
        assert "could not be observed" in workspace._action_detail.lower()
        assert workspace._commit_draft is not None
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_operation_settled_success_does_not_replay_over_later_draft(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    app = _RemountWorkspaceHarness(workspace)
    async with app.run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        subject.value = "Later same-binding draft"
        await pilot.pause()
        workspace.query_one(
            "#file-notes-git-commit-cancel",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "list",
            "later draft did not return to the commit list",
        )

        old_cycle = asyncio.create_task(
            asyncio.sleep(
                0,
                result=CommitOutcome(
                    "succeeded",
                    "An older retained commit succeeded.",
                ),
            )
        )
        await old_cycle
        git_service._commit_cycle = old_cycle
        git_service._commit_operation = RetainedCommitOperation(
            binding,
            "commit",
            old_cycle,
        )

        host = app.query_one("#remount-workspace-host", Vertical)
        await host.remove_children()
        await _wait_until(
            pilot,
            lambda: not workspace._active,
            "workspace did not unmount",
        )
        await host.mount(workspace)
        await _wait_until(
            pilot,
            lambda: workspace._active,
            "workspace did not remount",
        )
        await pilot.pause(0.1)

        assert workspace._git_panel_widget.commit_phase == "list"
        assert workspace._commit_draft is not None
        assert workspace._commit_draft.subject == "Later same-binding draft"
        workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "form",
            "later draft did not reopen after remount",
        )
        assert subject.value == "Later same-binding draft"
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_guarded_commit_draft_survives_edit_block_and_panel_replacement(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        await _open_guarded_commit_form(workspace, git_service, pilot)
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        body = workspace.query_one(
            "#file-notes-git-commit-body-input",
            TextArea,
        )
        subject.value = "Draft survives presentation churn"
        body.load_text("Literal retained body")
        await pilot.pause()

        await _review_guarded_commit(
            workspace,
            pilot,
            "Draft survives presentation churn",
        )
        workspace.query_one(
            "#file-notes-git-commit-edit",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_panel_widget.commit_phase == "form"
                and not editor.read_only
            ),
            "Edit did not return to the commit form",
        )
        assert not editor.read_only
        assert subject.value == "Draft survives presentation churn"
        assert body.text == "Literal retained body"

        git_service.review_results.append(
            CommitReviewResult(
                "blocked",
                message="The reviewed staged snapshot is stale.",
            )
        )
        workspace.query_one(
            "#file-notes-git-commit-review",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: "stale" in workspace._action_detail.lower(),
            "blocked review did not report its exact reason",
        )
        assert workspace._git_panel_widget.commit_phase == "form"
        assert not editor.read_only
        assert workspace._commit_draft is not None
        assert workspace._commit_draft.subject == ("Draft survives presentation churn")
        subject_error = workspace.query_one(
            "#file-notes-git-commit-subject-error",
            Static,
        )
        form_error = workspace.query_one(
            "#file-notes-git-commit-form-error",
            Static,
        )
        assert not subject.has_class("-invalid")
        assert not subject_error.display
        assert form_error.display
        assert _text(form_error) == "The reviewed staged snapshot is stale."
        review = workspace.query_one(
            "#file-notes-git-commit-review",
            Button,
        )
        await _wait_until(
            pilot,
            lambda: review.has_focus,
            "blocked review did not focus Review",
        )

        old_panel = workspace._git_panel_widget
        await old_panel.remove()
        replacement = LibraryFileNotesGitPanel()
        workspace._git_panel_widget = replacement
        await workspace.query_one("#file-notes-navigator", Vertical).mount(replacement)
        workspace._sync_navigator_mode()
        assert workspace._rehydrate_git_presentation()
        await _wait_until(
            pilot,
            lambda: replacement.commit_phase == "form",
            "replacement panel did not rehydrate the retained draft",
        )
        assert (
            replacement.query_one(
                "#file-notes-git-commit-subject",
                Input,
            ).value
            == "Draft survives presentation churn"
        )
        assert (
            replacement.query_one(
                "#file-notes-git-commit-body-input",
                TextArea,
            ).text
            == "Literal retained body"
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_guarded_commit_transient_discovery_preserves_exact_draft(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        body = workspace.query_one(
            "#file-notes-git-commit-body-input",
            TextArea,
        )
        subject.value = "Preserve through Git outage"
        body.load_text("Exact retained body")
        await pilot.pause()
        retained = workspace._commit_draft
        assert retained is not None

        git_service.discovery_result = DiscoveryResult(
            "unavailable",
            message="Git is temporarily unavailable",
        )
        await workspace._open_session_git()
        await pilot.pause()

        snapshot = owner.snapshot(binding)
        assert snapshot.trusted_repository is None
        assert snapshot.git_status is None
        assert workspace._commit_availability is None
        assert workspace._commit_draft == retained
        assert workspace._commit_view_phase == "list"
        assert not workspace._git_panel_widget.query_one(
            "#file-notes-git-commit-workflow"
        ).display
        assert not workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        ).display
        assert "draft was preserved" in workspace._action_detail.lower()

        git_service.discovery_result = None
        assert owner.publish_trust(binding, git_service.repository)
        await workspace._open_session_git()
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.status_calls) == 2
                and workspace.query_one(
                    "#file-notes-git-commit-staged",
                    Button,
                ).display
            ),
            "same repository did not restore commit availability",
        )
        workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "form",
            "preserved draft did not reopen",
        )
        assert subject.value == "Preserve through Git outage"
        assert body.text == "Exact retained body"
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_operation_blocker_preserves_valid_subject_presentation(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.commit_outcomes.append(
        CommitOutcome(
            "blocked",
            "The branch changed before commit confirmation.",
        )
    )
    async with _WorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        await _review_guarded_commit(
            workspace,
            pilot,
            "Still-valid commit subject",
        )
        workspace.query_one(
            "#file-notes-git-commit-confirm",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_panel_widget.commit_phase == "form"
                and workspace._action_detail
                == "The branch changed before commit confirmation."
            ),
            "confirmation blocker did not restore the commit form",
        )
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        subject_error = workspace.query_one(
            "#file-notes-git-commit-subject-error",
            Static,
        )
        form_error = workspace.query_one(
            "#file-notes-git-commit-form-error",
            Static,
        )
        review = workspace.query_one(
            "#file-notes-git-commit-review",
            Button,
        )
        await _wait_until(
            pilot,
            lambda: review.has_focus,
            "confirmation blocker did not focus Review",
        )

        assert subject.value == "Still-valid commit subject"
        assert not subject.has_class("-invalid")
        assert not subject_error.display
        assert form_error.display
        assert _text(form_error) == ("The branch changed before commit confirmation.")
        assert workspace._commit_draft is not None
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.parametrize(
    ("outcome", "result_label"),
    (
        (
            CommitOutcome(
                "failed_unchanged",
                "Git did not create a commit; state is unchanged.",
            ),
            "Failed unchanged",
        ),
        (
            CommitOutcome(
                "uncertain",
                "Commit outcome is uncertain; inspect the exact attempt.",
            ),
            "Uncertain",
        ),
    ),
)
@pytest.mark.asyncio
async def test_commit_operation_announces_checking_committing_and_result(
    tmp_path: Path,
    outcome: CommitOutcome,
    result_label: str,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.confirmation_release = asyncio.Event()
    git_service.commit_release = asyncio.Event()
    git_service.commit_outcomes.append(outcome)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        await _open_guarded_commit_form(workspace, git_service, pilot)
        await _review_guarded_commit(workspace, pilot, "Typed outcome draft")
        workspace.query_one(
            "#file-notes-git-commit-confirm",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_panel_widget.commit_phase == "confirming"
                and workspace._action_detail == "Checking commit before branch update…"
            ),
            "confirm preflight status was not announced",
        )
        assert (
            _text(workspace.query_one("#file-notes-action-status", Static))
            == "Checking commit before branch update…"
        )

        git_service.confirmation_release.set()
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_panel_widget.commit_phase == "executing"
                and workspace._action_detail == "Committing 2 session notes…"
            ),
            "commit execution status was not announced",
        )
        git_service.commit_release.set()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "result",
            "typed commit result did not render",
        )

        assert workspace._action_detail == outcome.message
        assert (
            _text(
                workspace.query_one(
                    "#file-notes-git-commit-result-state",
                    Static,
                )
            )
            == result_label
        )
        assert workspace._commit_draft is not None
        assert workspace._commit_draft.subject == "Typed outcome draft"
        assert not editor.read_only
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.parametrize(
    ("terminal", "draft_survives"),
    (
        (
            CommitOutcome(
                "failed_unchanged",
                "Later proof shows the branch and index are unchanged.",
            ),
            True,
        ),
        (
            CommitOutcome(
                "succeeded",
                "Later proof confirms the reviewed commit succeeded.",
                commit_object_id="b" * 40,
                committed_note_count=2,
            ),
            False,
        ),
    ),
)
@pytest.mark.asyncio
async def test_commit_operation_repeated_check_again_converges_without_retry(
    tmp_path: Path,
    terminal: CommitOutcome,
    draft_survives: bool,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.recovery_outcomes.extend(
        (
            CommitOutcome(
                "uncertain",
                "The retained attempt still cannot be classified.",
            ),
            terminal,
        )
    )
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        subject.value = "Recovery-only draft"
        await pilot.pause()
        uncertain = CommitOutcome(
            "uncertain",
            "Commit outcome is uncertain; check the retained attempt.",
        )

        def expose_check_again(
            outcome: CommitOutcome,
            *,
            can_check_again: bool,
        ) -> None:
            projection_type = _panel_projection_type("CommitResultProjection")
            projection = projection_type(
                outcome,
                CommitRecoveryProjection(outcome.message, can_check_again),
            )
            workspace._commit_result_projection = projection
            workspace._commit_view_phase = "result"
            workspace._git_panel_widget.render_commit_result(projection)

        expose_check_again(uncertain, can_check_again=False)
        await pilot.pause()
        workspace.query_one(
            "#file-notes-git-commit-check-again",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.recovery_calls) == 1
                and workspace._git_panel_widget.commit_phase == "result"
            ),
            "first retained recovery did not settle",
        )
        first_result = workspace._commit_result_projection
        assert first_result is not None
        assert first_result.outcome.state == "uncertain"

        workspace.query_one(
            "#file-notes-git-commit-check-again",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: (
                len(git_service.recovery_calls) == 2
                and (
                    workspace._git_panel_widget.commit_phase == "list"
                    if terminal.state == "succeeded"
                    else workspace._git_panel_widget.commit_phase == "result"
                )
            ),
            "second retained recovery did not converge",
        )

        assert git_service.commit_calls == []
        assert workspace._action_detail == terminal.message
        assert (workspace._commit_draft is not None) is draft_survives
        if draft_survives:
            assert subject.value == "Recovery-only draft"
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.parametrize(
    ("save_state", "expected"),
    (
        ("dirty", "save the note"),
        ("saving", "save the note"),
        ("conflict", "conflict"),
        ("error", "save error"),
    ),
)
@pytest.mark.asyncio
async def test_commit_editor_lease_blocks_every_unsettled_save_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    save_state: str,
    expected: str,
) -> None:
    (
        _root,
        owner,
        binding,
        replica,
        _git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        observed_read_only = False

        async def unsettled_flush() -> bool:
            nonlocal observed_read_only
            observed_read_only = editor.read_only
            workspace._set_save_state(save_state)  # type: ignore[arg-type]
            return False

        monkeypatch.setattr(workspace, "flush_pending_work", unsettled_flush)
        lease = workspace._acquire_editor_read_only(binding)
        assert lease is not None
        assert not await workspace._settle_commit_editor(lease)

        assert observed_read_only
        assert expected in workspace._action_detail.lower()
        assert not editor.read_only
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
@pytest.mark.asyncio
async def test_commit_editor_lease_releases_when_flush_is_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    (
        _root,
        owner,
        binding,
        replica,
        _git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)

        async def interrupted_flush() -> bool:
            raise error_type("flush interrupted")

        monkeypatch.setattr(workspace, "flush_pending_work", interrupted_flush)
        lease = workspace._acquire_editor_read_only(binding)
        assert lease is not None
        workspace._commit_editor_lease = lease

        with pytest.raises(error_type, match="flush interrupted"):
            await workspace._settle_commit_editor(lease)

        assert workspace._commit_editor_lease is None
        assert not editor.read_only
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_operation_active_child_finalizes_while_workspace_unmounted(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.confirmation_release = asyncio.Event()
    git_service.confirmation_release.set()
    git_service.commit_release = asyncio.Event()
    app = _RemountWorkspaceHarness(workspace)
    async with app.run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        await _open_guarded_commit_form(workspace, git_service, pilot)
        await _review_guarded_commit(workspace, pilot, "Unmounted child")
        workspace.query_one(
            "#file-notes-git-commit-confirm",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "executing",
            "commit child did not start",
        )

        host = app.query_one("#remount-workspace-host", Vertical)
        await host.remove_children()
        git_service.commit_release.set()
        operation = git_service.retained_commit_operation(binding)
        assert operation is not None
        outcome = await operation.wait()
        assert isinstance(outcome, CommitOutcome)
        assert outcome.state == "failed_unchanged"
        await _wait_until(
            pilot,
            lambda: (
                not owner.mutation_active(binding)
                and workspace._commit_editor_lease is None
                and not editor.read_only
            ),
            "process-owned settlement did not finalize while unmounted",
        )

        await host.mount(workspace)
        await _wait_until(
            pilot,
            lambda: (
                workspace._active
                and workspace._git_panel_widget.commit_phase == "result"
            ),
            "settled child outcome did not rehydrate",
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_40x20_keyboard_flow_keeps_navigator_and_editor_alternate(
    tmp_path: Path,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    git_service.confirmation_release = asyncio.Event()
    git_service.confirmation_release.set()
    git_service.commit_release = asyncio.Event()
    async with _WorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("folder/one.md")
        assert workspace.editor_visible
        assert not workspace.navigator_visible
        workspace.query_one("#file-notes-back", Button).focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: workspace.navigator_visible and not workspace.editor_visible,
            "narrow Back did not restore the alternate Navigator view",
        )

        git_service.rows = (
            _row("owned", group_id=1, unstage_eligible=True),
            _row("owned", group_id=2, unstage_eligible=True),
        )
        await _show_manage(workspace, pilot)
        entry = workspace.query_one("#file-notes-session-changes", Button)
        entry.focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                workspace.query_one(
                    "#file-notes-git-commit-staged",
                    Button,
                ).display
            ),
            "40x20 commit availability did not render",
        )
        assert workspace.editor_visible
        assert not workspace.navigator_visible
        shell = workspace.query_one("#library-file-notes-reader-shell")
        assert not shell.effective_layout.items_open
        assert shell.effective_layout.priority_pane is None

        commit = workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        )
        commit.focus()
        await pilot.press("enter")
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        await _wait_until(
            pilot,
            lambda: subject.has_focus,
            "40x20 form did not focus Subject",
        )
        await pilot.press(*tuple("Narrow commit"))
        workspace.query_one(
            "#file-notes-git-commit-review",
            Button,
        ).focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "review",
            "40x20 keyboard Review did not render",
        )
        edit = workspace.query_one("#file-notes-git-commit-edit", Button)
        cancel = workspace.query_one(
            "#file-notes-git-commit-cancel",
            Button,
        )
        confirm = workspace.query_one(
            "#file-notes-git-commit-confirm",
            Button,
        )
        assert edit.has_focus
        assert edit.region.y == cancel.region.y
        assert confirm.region.y > edit.region.y
        panel_bounds = workspace._git_panel_widget.content_region
        for button in (edit, cancel, confirm):
            assert button.region.x >= panel_bounds.x
            assert button.region.right <= panel_bounds.right
            assert button.region.y >= panel_bounds.y
            assert button.region.bottom <= panel_bounds.bottom
            assert button.render().plain == str(button.label)
        confirm.focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "executing",
            "40x20 Confirm did not render the running state",
        )
        assert workspace.query_one(
            "#file-notes-editor",
            TextArea,
        ).read_only
        assert (
            _text(
                workspace.query_one(
                    "#file-notes-git-commit-execution-title",
                    Static,
                )
            )
            == "Committing 2 session notes..."
        )
        assert (
            _text(
                workspace.query_one(
                    "#file-notes-git-commit-execution-detail",
                    Static,
                )
            )
            == "Git is updating the branch; cancellation is unavailable."
        )

        git_service.commit_release.set()
        await _wait_until(
            pilot,
            lambda: workspace._git_panel_widget.commit_phase == "result",
            "40x20 terminal result did not render",
        )
        assert (
            _text(
                workspace.query_one(
                    "#file-notes-git-commit-result-state",
                    Static,
                )
            )
            == "Failed unchanged"
        )
        assert (
            _text(
                workspace.query_one(
                    "#file-notes-git-commit-result-message",
                    Static,
                )
            )
            == "Git did not create a commit; state is unchanged."
        )
        assert not workspace.query_one(
            "#file-notes-editor",
            TextArea,
        ).read_only
        await _assert_visible_panel_buttons_fit(
            workspace._git_panel_widget,
            pilot,
            allow_compact_label_clip=True,
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_1000_note_repository_reviews_only_session_set(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    for index in range(1000):
        (root / f"note-{index:04d}.md").write_text(
            f"note {index}\n",
            encoding="utf-8",
        )
    owner = FileNotesSessionOwner()
    binding = owner.select_root(root)
    for index in range(4):
        assert owner.record_change(
            binding,
            SessionChange("modified", f"note-{index:04d}.md"),
        )
    rows = tuple(
        _row(
            "owned",
            group_id=index,
            unstage_eligible=True,
            source_path=f"note-{index - 1:04d}.md",
        )
        for index in range(1, 5)
    )
    git_service = _FakeGitService(owner, rows)
    owner.attach_git_service(git_service)
    assert owner.publish_trust(binding, git_service.repository)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        session_owner=owner,
        poll_interval=10,
        autosave_delay=10,
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized and len(workspace._entries) == 1000,
            "1,000-note scan did not finish",
            attempts=300,
        )
        assert await workspace.open_path("note-0000.md")
        await _show_manage(workspace, pilot)
        workspace.query_one("#file-notes-session-changes", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace.query_one(
                    "#file-notes-git-commit-staged",
                    Button,
                ).display
            ),
            "representative commit availability did not render",
        )
        assert (
            str(
                workspace.query_one(
                    "#file-notes-git-commit-staged",
                    Button,
                ).label
            )
            == "Commit staged (4)"
        )
        workspace.query_one(
            "#file-notes-git-commit-staged",
            Button,
        ).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace._git_panel_widget.commit_phase == "form"
                and workspace._commit_draft is not None
            ),
            "representative commit form did not bind its draft",
        )
        await _review_guarded_commit(
            workspace,
            pilot,
            "Representative four-note session",
        )

        review = workspace._commit_review_projection
        assert review is not None
        assert review.review.included_note_count == 4
        assert len(review.included_notes) == 4
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_commit_focus_retry_never_steals_workflow_focus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        _root,
        owner,
        _binding,
        replica,
        git_service,
        workspace,
    ) = _workspace_fixture(tmp_path)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _open_guarded_commit_form(workspace, git_service, pilot)
        subject = workspace.query_one(
            "#file-notes-git-commit-subject",
            Input,
        )
        subject.focus()
        await _wait_until(
            pilot,
            lambda: subject.has_focus,
            "commit Subject did not receive focus",
        )
        redirected: list[Widget] = []
        capture_redirects = False
        original_set_focus = workspace.screen.set_focus

        def record_redirect(widget: Widget, **_kwargs: object) -> None:
            if capture_redirects:
                redirected.append(widget)
            original_set_focus(widget, **_kwargs)

        monkeypatch.setattr(workspace.screen, "set_focus", record_redirect)
        await pilot.pause()

        async def assert_retry_preserves(target: Widget) -> None:
            nonlocal capture_redirects
            target.focus()
            await _wait_until(
                pilot,
                lambda: target.has_focus,
                f"{target.id} did not receive focus",
            )
            redirected.clear()
            capture_redirects = True
            workspace._focus_session_git_panel(retries_remaining=0)
            capture_redirects = False
            assert target.has_focus
            assert redirected == []

        await assert_retry_preserves(subject)
        workspace._git_panel_widget.render_commit_review(_commit_review_projection())
        await pilot.pause()
        edit = workspace.query_one("#file-notes-git-commit-edit", Button)
        disclosure = workspace.query_one(
            "#file-notes-git-commit-included-toggle",
            Button,
        )
        await assert_retry_preserves(edit)
        await assert_retry_preserves(disclosure)

        uncertain = CommitOutcome(
            "uncertain",
            "The exact attempt still requires inspection.",
        )
        workspace._git_panel_widget.render_commit_result(
            _commit_result_projection(
                uncertain,
                can_check_again=True,
            )
        )
        await pilot.pause()
        await assert_retry_preserves(
            workspace.query_one(
                "#file-notes-git-commit-check-again",
                Button,
            )
        )
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


# --- task-32248: the panel's printed keyboard contract -----------------------


@pytest.mark.asyncio
async def test_first_ready_status_focuses_the_session_git_row_list() -> None:
    """AC#1: after 'Trust and check status', focus lands on the status list.

    Reproduced live at 235x52 on dev 4a14b3f36f: the trust button hides
    when trust lands, `_repair_hidden_focus` rescued focus onto Refresh,
    and the panel's own line -- "Up/Down select · Tab actions · Enter run"
    -- was then true of nothing. Down/Tab/Enter left `git status`
    unchanged.
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)

    async with app.run_test(size=(120, 40)) as pilot:
        panel.render_untrusted("/canonical/repository")
        await pilot.pause()
        panel.query_one("#file-notes-git-trust", Button).focus()
        await pilot.pause()

        panel.render_status(_status(_row("unstaged", stage_action="stage")))
        await _wait_until(
            pilot,
            lambda: panel.query_one("#file-notes-git-rows", ListView).has_focus,
            "Session Git did not focus its status list after trust",
        )


@pytest.mark.asyncio
async def test_tab_from_the_row_list_reaches_stage() -> None:
    """AC#2/AC#3: "Tab actions · Enter run" from the state the panel opens in."""
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)

    async with app.run_test(size=(120, 40)) as pilot:
        panel.render_untrusted("/canonical/repository")
        await pilot.pause()
        panel.query_one("#file-notes-git-trust", Button).focus()
        await pilot.pause()
        panel.render_status(_status(_row("unstaged", stage_action="stage")))
        await _wait_until(
            pilot,
            lambda: panel.query_one("#file-notes-git-rows", ListView).has_focus,
            "Session Git did not focus its status list after trust",
        )

        await pilot.press("tab")
        stage = panel.query_one("#file-notes-git-stage-selected", Button)
        assert stage.has_focus, "Tab from the row list did not reach Stage"

        await pilot.press("enter")
        await pilot.pause()
        assert any(
            isinstance(message, LibraryFileNotesGitPanel.StageRequested)
            for message in app.messages
        ), "Enter on the focused Stage action ran nothing"


@pytest.mark.asyncio
async def test_stage_renders_next_to_the_row_it_acts_on() -> None:
    """AC#3: not at the pane floor -- live capture had 24 rows between them."""
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)

    async with app.run_test(size=(120, 40)) as pilot:
        panel.render_status(_status(_row("unstaged", stage_action="stage")))
        await _wait_until(
            pilot,
            lambda: len(panel.query(".file-notes-git-row")) == 1,
            "Git row did not mount",
        )
        await pilot.pause()
        row = panel.query_one(".file-notes-git-row", Widget)
        stage = panel.query_one("#file-notes-git-stage-selected", Button)
        distance = stage.region.y - (row.region.y + row.region.height)
        assert 0 <= distance <= 6, (
            f"Stage renders {distance} rows below the row it acts on"
        )


@pytest.mark.asyncio
async def test_a_later_status_refresh_does_not_steal_focus() -> None:
    """The entry focus is an ENTRY focus: Refresh must not yank it back.

    The wait below is on the render-rows WORKER draining, not on the rows
    being queryable: the rows are extended into the list before
    ``_render_rows``'s ``finally`` decides about focus, so waiting on the
    query left the first render's deferred focus move still in flight and
    this test was 3-in-10 red against its own fix (review F1).
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)

    async with app.run_test(size=(120, 40)) as pilot:
        panel.render_status(_status(_row("unstaged", stage_action="stage")))
        await _drain_git_row_render(pilot, panel)

        back = panel.query_one("#file-notes-git-back", Button)
        back.focus()
        await pilot.pause()

        panel.render_status(_status(_row("unstaged", stage_action="stage")))
        await _drain_git_row_render(pilot, panel)
        assert back.has_focus


@pytest.mark.asyncio
async def test_focus_moved_inside_the_panel_while_rows_mount_is_not_stolen() -> None:
    """AC#1 is an ENTRY focus, and only for a focus nobody has touched.

    Review F1: the first re-check asked "is focus anywhere inside this
    panel", which cannot tell "the user Tabbed to Refresh while the rows
    were mounting" apart from "nothing moved". Identity can.
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    render_rows = panel._render_rows
    render_started = asyncio.Event()
    release_rows = asyncio.Event()

    async def blocked_render_rows(generation, group_id, rows) -> None:
        render_started.set()
        await release_rows.wait()
        await render_rows(generation, group_id, rows)

    panel._render_rows = blocked_render_rows
    async with app.run_test(size=(120, 40)) as pilot:
        # Enter through CHECKING, not through Trust: trust landing hides the
        # trust button, and Textual then moves focus itself -- to Back, which
        # is also where this test moves it, so the two are indistinguishable.
        # From checking, this render hides nothing.
        panel.render_checking("/canonical/repository")
        await pilot.pause()
        panel.query_one("#file-notes-git-refresh", Button).focus()
        await pilot.pause()

        panel.render_status(_status(_row("unstaged", stage_action="stage")))
        await _wait_until(
            pilot,
            render_started.is_set,
            "Git row replacement did not start",
        )
        # The user moves focus INSIDE Session Git while the rows mount.
        back = panel.query_one("#file-notes-git-back", Button)
        back.focus()
        await pilot.pause()

        release_rows.set()
        await _drain_git_row_render(pilot, panel)
        assert back.has_focus, repr(panel.screen.focused)


class _HostedPanelHarness(_PanelHarness):
    """The panel inside ``#fenced-host``, removable like a Library recomposition."""

    def compose(self) -> ComposeResult:
        yield Vertical(self.panel, id="fenced-host")


class _FencedQuitHarness(_HostedPanelHarness):
    """Hold one worker render of a hosted panel, and quit like ``TldwCli``.

    ``TldwCli._shutdown`` sets ``App._exit`` -- Textual's mount fence, under
    which every widget reads ``is_attached`` False -- and then awaits its
    app-owned drains while every widget is still alive. A plain ``App.exit()``
    cannot show the quit bug: Textual closes the widgets first, and a closing
    ListView ignores the mount. Once ``hold`` is set, the panel's
    ``render_name`` render waits for ``release``; the stand-in drain releases
    it and waits for it to land.
    """

    def __init__(self, panel: LibraryFileNotesGitPanel, render_name: str) -> None:
        super().__init__(panel)
        self.hold = False
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        #: ``(App._exit, panel._pruning)`` as each held render resumed.
        self.resumed: list[tuple[bool, bool]] = []
        self._landed = asyncio.Event()
        render = getattr(panel, render_name)

        async def held_render(*args) -> None:
            if not self.hold:
                await render(*args)
                return
            try:
                self.started.set()
                await self.release.wait()
                self.resumed.append((self._exit, panel._pruning))
                await render(*args)
            finally:
                self._landed.set()

        setattr(panel, render_name, held_render)

    async def _shutdown(self) -> None:
        self._exit = True
        self.release.set()
        if self.started.is_set():
            await asyncio.wait_for(self._landed.wait(), timeout=5)
        await super()._shutdown()


def _render_held_kind(
    panel: LibraryFileNotesGitPanel, render_name: str, n: int
) -> None:
    """Start the panel's ``render_name`` worker render with distinct content."""
    if render_name == "_render_rows":
        panel.render_status(_status(_row("unstaged", group_id=n, stage_action="stage")))
    else:
        panel.render_commit_review(
            _commit_review_projection(paths=(("Modified", f"folder/{n}.md"),))
        )


async def _hold_a_second_render(
    app: _FencedQuitHarness, pilot, render_name: str
) -> None:
    """Settle one render (the rescan's rows already on screen), hold the next."""
    await pilot.pause()
    _render_held_kind(app.panel, render_name, 1)
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    app.hold = True
    _render_held_kind(app.panel, render_name, 2)
    await _wait_until(pilot, app.started.is_set, f"{render_name} did not start")


@pytest.mark.asyncio
@pytest.mark.parametrize("render_name", ["_render_rows", "_render_commit_review_notes"])
async def test_a_git_render_resuming_after_quit_does_nothing(render_name: str) -> None:
    """TASK-36527: a worker render that lands after quit starts is a no-op.

    The render is held until quit has set the mount fence, then lands during
    the shutdown drain. RED before the fix: leaving ``run_test`` raises
    ``WorkerFailed: MountError("Can't mount widget(s) before
    ListView(id='file-notes-git-rows') is mounted")`` (``...-commit-included-
    notes`` for the commit review) -- in the app, a worker error ending quit.
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _FencedQuitHarness(panel, render_name)
    async with app.run_test(size=(120, 40)) as pilot:
        await _hold_a_second_render(app, pilot, render_name)
    # Without this, a render cancelled before it resumed would turn the test
    # green without ever reaching the guard.
    assert app.resumed == [(True, False)], "the held render never resumed under quit"
    if render_name == "_render_rows":
        assert panel._replacing_rows, "the late render still synced the panel"


@pytest.mark.asyncio
@pytest.mark.parametrize("render_name", ["_render_rows", "_render_commit_review_notes"])
async def test_a_git_render_resuming_during_removal_ends_quietly(
    render_name: str,
) -> None:
    """TASK-36527 AC#3: the panel is removed (a Library recomposition) mid-render.

    Removal sets ``_pruning`` on the whole subtree at once, while
    ``is_attached`` stays True; the children exit first, and the panel's
    workers are cancelled only at its own Unmount. RED with an
    ``is_attached``-only guard: ``WorkerFailed: NoMatches`` for
    ``#file-notes-git-empty`` (rows) or ``#file-notes-git-commit-included-
    selected`` (commit review), an app exit.
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _FencedQuitHarness(panel, render_name)
    async with app.run_test(size=(120, 40)) as pilot:
        await _hold_a_second_render(app, pilot, render_name)
        removal = app.query_one("#fenced-host").remove()
        app.release.set()
        await removal
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
    assert app.resumed == [(False, True)], "the held render never resumed mid-removal"


@pytest.mark.asyncio
async def test_a_git_row_fit_during_partial_removal_ends_quietly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-41218: a remaining primary child does not make a pruning row safe.

    Hold only the primary child's real exit while the secondary exits normally.
    The fitter's mounted/children guard then admits this genuine partial
    teardown and raises NoMatches for the secondary before the lifecycle fix.
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    async with _PanelHarness(panel).run_test(size=(120, 40)) as pilot:
        panel.render_status(_status(_row("unstaged", stage_action="stage")))
        await _drain_git_row_render(pilot, panel)
        row = panel.query_one(".file-notes-git-row", git_panel_module._SessionGitListItem)
        primary = row.query_one(".file-notes-git-row-primary", Static)
        secondary = row.query_one(".file-notes-git-row-secondary", Static)
        secondary_task = secondary._task
        assert secondary_task is not None
        release_primary = asyncio.Event()
        real_exit = primary._message_loop_exit

        async def held_primary_exit() -> None:
            await release_primary.wait()
            await real_exit()

        monkeypatch.setattr(primary, "_message_loop_exit", held_primary_exit)
        removal = row.remove()
        try:
            await secondary_task
            assert row.is_mounted and row.is_attached and row._pruning
            assert tuple(row.children) == (primary,)
            row._fit_copy()
        finally:
            release_primary.set()
            await removal
        await pilot.pause()
        assert not row.is_attached


@pytest.mark.asyncio
async def test_a_commit_focus_landing_during_removal_ends_quietly() -> None:
    """TASK-36527: the commit review's deferred focus, panel removed first.

    RED with a phase-only guard: ``NoMatches('#file-notes-git-commit-edit')``
    out of the ``call_after_refresh`` callback (removing the panel itself; the
    host's removal happened not to reach the callback). The notes render is
    held, so only the focus callback can raise here.
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _FencedQuitHarness(panel, "_render_commit_review_notes")
    app.hold = True
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel.render_commit_review(_commit_review_projection())
        await panel.remove()
        await pilot.pause()
    assert not panel.is_attached


@pytest.mark.asyncio
async def test_a_commit_notes_render_removed_during_its_mount_ends_quietly() -> None:
    """TASK-36527: a removal that starts while the notes mount is awaited.

    The patched ``extend`` mounts the notes, then starts the host's removal
    and waits for ``#file-notes-git-commit-included-selected`` to exit: the
    children go first, and the panel's worker is cancelled only at its own
    Unmount. RED without the post-``extend`` check: ``WorkerFailed:
    NoMatches`` for that Static, an app exit.
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _FencedQuitHarness(panel, "_render_commit_review_notes")
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        _render_held_kind(panel, "_render_commit_review_notes", 1)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        notes = panel.query_one("#file-notes-git-commit-included-notes", ListView)
        selected = panel.query_one("#file-notes-git-commit-included-selected", Static)
        real_extend = notes.extend
        removals: list[object] = []
        resumed_pruning: list[bool] = []

        async def extend_then_remove(items) -> None:
            await real_extend(items)
            removals.append(app.query_one("#fenced-host").remove())
            await selected._task
            resumed_pruning.append(panel._pruning)

        notes.extend = extend_then_remove
        _render_held_kind(panel, "_render_commit_review_notes", 2)
        await _wait_until(pilot, lambda: bool(removals), "the notes never mounted")
        await removals[0]
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
    assert resumed_pruning == [True], "the render never resumed mid-removal"


@pytest.mark.asyncio
@pytest.mark.parametrize("callback", ["list", "operation"])
async def test_a_push_focus_landing_during_removal_ends_quietly(callback: str) -> None:
    """TASK-36527: the push list's and push operation's deferred focus.

    ``return_to_push_list`` and ``restore_push_focus`` defer their focus with
    ``call_after_refresh``; the panel is removed before it lands. RED with an
    ``is_attached``-only guard: ``NoMatches`` out of the callback.
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        if callback == "list":
            panel.return_to_push_list()
        else:
            panel.restore_push_focus(
                panel._push_phase, panel._push_operation_id, "#file-notes-git-back"
            )
        await panel.remove()
        await pilot.pause()
    assert not panel.is_attached


def _push_review(panel: LibraryFileNotesGitPanel) -> None:
    from Tests.UI.test_library_file_notes_git_push import _push_panel_review_projection

    panel.render_push_review(_push_panel_review_projection(), operation_id=1)


def _push_offer(panel: LibraryFileNotesGitPanel) -> None:
    from Tests.UI.test_library_file_notes_git_push import _push_availability_projection

    panel.render_push_availability(_push_availability_projection())


#: Each panel entry point the workspace calls, called mid-removal, and the
#: state it must still leave behind for the remount to re-project.
_ENTRY_POINTS: dict[
    str,
    tuple[
        Callable[[LibraryFileNotesGitPanel], object],
        Callable[[LibraryFileNotesGitPanel], bool],
    ],
] = {
    "render_status": (
        lambda p: p.render_status(_status(_row("unstaged"))),
        lambda p: p._status_ready and len(p.rows) == 1,
    ),
    "render_untrusted": (
        lambda p: p.render_untrusted("/canonical/repository"),
        lambda p: p._trust_available,
    ),
    "render_checking": (
        lambda p: p.render_checking("/canonical/repository"),
        lambda p: p._trusted,
    ),
    "render_unavailable": (
        lambda p: p.render_unavailable("Git is unavailable."),
        lambda p: p._repository_text == "Repository: unavailable",
    ),
    "mark_stale": (
        lambda p: p.mark_stale(),
        lambda p: p._current_status_text.startswith("Status: STALE"),
    ),
    "set_mutating": (lambda p: p.set_mutating(True, "Staging…"), lambda p: p._mutating),
    "set_current_status": (
        lambda p: p.set_current_status("Status: CHECKING"),
        lambda p: p._current_status_text == "Status: CHECKING",
    ),
    "set_last_action": (
        lambda p: p.set_last_action("Staged 1 note."),
        lambda p: p._last_action_text == "Staged 1 note.",
    ),
    "clear_last_action": (
        lambda p: p.clear_last_action(),
        lambda p: p._last_action_text == "",
    ),
    "render_commit_availability": (
        lambda p: p.render_commit_availability(_commit_draft_projection()),
        lambda p: p._commit_availability is not None,
    ),
    "clear_commit_availability": (
        lambda p: p.clear_commit_availability(),
        lambda p: p._commit_availability is None,
    ),
    "invalidate_commit_binding": (
        lambda p: p.invalidate_commit_binding(),
        lambda p: p.commit_phase == "list",
    ),
    "render_commit_form": (
        lambda p: p.render_commit_form(_commit_draft_projection()),
        lambda p: p.commit_phase == "form" and p._active_commit_draft is not None,
    ),
    "render_commit_checking": (
        lambda p: p.render_commit_checking(),
        lambda p: p.commit_phase == "checking",
    ),
    "render_commit_review": (
        lambda p: p.render_commit_review(_commit_review_projection()),
        lambda p: p.commit_phase == "review" and len(p._commit_notes) == 2,
    ),
    "render_commit_confirming": (
        lambda p: p.render_commit_confirming(),
        lambda p: p.commit_phase == "confirming",
    ),
    "render_commit_executing": (
        lambda p: p.render_commit_executing(
            git_panel_module.CommitExecutionProjection(1)
        ),
        lambda p: p.commit_phase == "executing",
    ),
    "render_commit_recovery_checking": (
        lambda p: p.render_commit_recovery_checking(),
        lambda p: p.commit_phase == "executing",
    ),
    "render_commit_result": (
        lambda p: p.render_commit_result(
            _commit_result_projection(CommitOutcome("cancelled", "Cancelled."))
        ),
        lambda p: p.commit_phase == "result" and p._commit_result is not None,
    ),
    "return_to_commit_list": (
        lambda p: p.return_to_commit_list(),
        lambda p: p.commit_phase == "list" and p._commit_review is None,
    ),
    "render_push_availability": (
        _push_offer,
        lambda p: p._push_availability is not None,
    ),
    "clear_push_availability": (
        lambda p: p.clear_push_availability(),
        lambda p: p._push_availability is None,
    ),
    "render_push_review": (
        _push_review,
        lambda p: p.push_phase == "review" and p._push_operation_id == 1,
    ),
    "render_push_progress": (
        lambda p: p.render_push_progress("checking_remote", operation_id=1),
        lambda p: p.push_phase == "checking_remote",
    ),
    "render_push_result": (
        lambda p: p.render_push_result(
            git_panel_module.PushPanelResultProjection(
                "Pushed", "Done.", "back_to_session"
            ),
            operation_id=1,
        ),
        lambda p: p.push_phase == "result" and p._push_result is not None,
    ),
    "return_to_push_list": (
        lambda p: p.return_to_push_list(),
        lambda p: p.push_phase == "list" and p._push_operation_id is None,
    ),
    "restore_push_focus": (
        lambda p: p.restore_push_focus("list", None, "#file-notes-git-back"),
        lambda p: True,
    ),
}
#: Entry points that leave a state: they start from a commit that is executing
#: behind a push review, with a last action on screen.
_LEAVES_A_STATE = {
    "return_to_commit_list",
    "invalidate_commit_binding",
    "return_to_push_list",
    "clear_last_action",
}


def _show_workflows_and_last_action(panel: LibraryFileNotesGitPanel) -> None:
    panel.render_commit_executing(git_panel_module.CommitExecutionProjection(1))
    _push_review(panel)
    panel.set_last_action("Staged earlier.")


@pytest.mark.asyncio
@pytest.mark.parametrize("removed", [False, True], ids=["mid-removal", "removed"])
@pytest.mark.parametrize("entry", sorted(_ENTRY_POINTS))
async def test_a_panel_entry_called_during_removal_does_nothing(
    entry: str, removed: bool
) -> None:
    """TASK-36527 review rounds 3-4: a workspace task outlives a removal.

    The push observer is a plain task, and workspace workers are cancelled
    only at the workspace's own Unmount, so either can call into the panel
    after its children are gone but while it is still attached, or after the
    panel is detached. The call must not raise (RED: ``NoMatches``), and it
    must still record the state
    a remount re-projects -- the phase above all (RED at 3efa4df463: a
    commit that succeeded mid-removal remounted on its "executing" screen).
    """
    call, recorded = _ENTRY_POINTS[entry]
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _HostedPanelHarness(panel)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        if entry in _LEAVES_A_STATE:
            _show_workflows_and_last_action(panel)
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert not recorded(panel), "the setup already shows the end state"
        removal = app.query_one("#fenced-host").remove()
        await asyncio.gather(*(child._task for child in panel.children))
        assert panel.is_attached and panel._pruning and not panel.children
        if removed:
            await removal
            assert not panel.is_attached
        call(panel)
        assert recorded(panel), f"{entry} dropped its state mid-removal"
        await removal
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()


@pytest.mark.asyncio
async def test_a_commit_that_settles_mid_removal_remounts_on_the_list() -> None:
    """TASK-36527 review round 4: the workspace's commit observer, on success,
    calls ``invalidate_commit_binding`` and ``return_to_commit_list``. Landing
    during a Library recomposition, they must still leave the list phase:
    ``_finish_mount`` re-projects ``commit_phase`` on remount, and nothing
    else resets it. RED at 3efa4df463: the remounted panel shows "executing".
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _HostedPanelHarness(panel)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel.render_commit_executing(git_panel_module.CommitExecutionProjection(1))
        await pilot.pause()
        removal = app.query_one("#fenced-host").remove()
        await asyncio.gather(*(child._task for child in panel.children))
        panel.invalidate_commit_binding()
        panel.return_to_commit_list()
        await removal
        await app.screen.mount(Vertical(panel, id="remounted-host"))
        await pilot.pause()
        await pilot.pause()
        assert panel.query_one("#file-notes-git-list-surface").display
        assert not panel.query_one("#file-notes-git-commit-workflow").display


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["_finish_mount", "_fit_fixed_regions"])
async def test_a_deferred_panel_refresh_landing_during_removal_does_nothing(
    target: str,
) -> None:
    """TASK-36527 review round 3: ``on_mount``/``on_resize`` queue these with
    ``call_after_refresh``, and the panel is removed before they land. RED
    without the guard: ``NoMatches`` out of the callback.
    """
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _HostedPanelHarness(panel)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel.call_after_refresh(getattr(panel, target))
        await panel.remove()
        await pilot.pause()


async def _drain_git_row_render(pilot, panel) -> None:
    """Wait until the row-render worker has finished, `finally` included."""
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    for _ in range(_ASYNC_POLL_ATTEMPTS):
        if not panel._replacing_rows:
            await pilot.pause()
            return
        await asyncio.sleep(_ASYNC_POLL_INTERVAL_SECONDS)
    raise AssertionError("Git row render did not settle")


async def _wait_for_current_git_row_projection_panel(panel) -> None:
    row_list = panel.query_one("#file-notes-git-rows", ListView)
    for _ in range(_ASYNC_POLL_ATTEMPTS):
        if (
            len(panel.query(".file-notes-git-row")) == len(panel.rows)
            and row_list.display is bool(panel.rows)
        ):
            return
        await asyncio.sleep(_ASYNC_POLL_INTERVAL_SECONDS)
    raise AssertionError("Git row projection did not settle")


# --- task-32265: the disclosure's two machine-shaped strings -----------------


def test_one_session_note_is_not_plural() -> None:
    assert git_panel_module._session_note_count(1) == "1 session note"
    assert git_panel_module._session_note_count(0) == "0 session notes"
    assert git_panel_module._session_note_count(2) == "2 session notes"


def test_a_branch_renders_as_its_short_name() -> None:
    assert git_panel_module._branch_for_display("refs/heads/main") == "main"
    assert (
        git_panel_module._branch_for_display("refs/heads/feature/session-git")
        == "feature/session-git"
    )
    assert git_panel_module._branch_for_display("main") == "main"


@pytest.mark.asyncio
async def test_commit_form_meta_pluralises_and_shortens_the_branch() -> None:
    panel = LibraryFileNotesGitPanel()
    panel.styles.display = "block"
    app = _PanelHarness(panel)

    async with app.run_test(size=(120, 40)) as pilot:
        panel.render_commit_form(
            _commit_draft_projection(
                branch="refs/heads/main",
                staged_note_count=1,
            )
        )
        await pilot.pause()
        meta = str(
            panel.query_one("#file-notes-git-commit-form-meta", Static).renderable
        )
        assert "Branch: main ·" in meta
        assert "1 session note staged" in meta
        assert "refs/heads" not in meta
        assert "1 session notes" not in meta
