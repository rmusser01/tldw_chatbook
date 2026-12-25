"""Review, Stop and partial-result controls for the Evals screen (ADR-403).

Moved out of ``evals_screen.py``, which is under a size ratchet. The explicit
metaclass is required: Textual only registers ``@on`` handlers on classes it
creates itself, so a plain mixin's handlers would silently never fire
(task-251).
"""

from __future__ import annotations

import asyncio

from textual import on
from textual.app import ComposeResult
from textual.message_pump import _MessagePumpMeta
from textual.widgets import Button, Static

from ...Evals.skill_eval.models import SkillEvalDepth
from ...Utils.input_validation import escape_markup
from ...Widgets.confirmation_dialog import ConfirmationDialog
from . import sample_bench
from .evals_state import EvalsSelection
from .library_rail import LibraryRail


class ExecutionControlMixin(metaclass=_MessagePumpMeta):
    """Bind evaluation runs to a reviewed plan and keep Stop reachable."""

    #: The plan the user last confirmed, consumed by the run it launched.
    _approved_execution: sample_bench.ExecutionReview | None = None
    _skill_progress = ""
    _last_run_progress = "Starting"
    _partial_group_id: str | None = None

    def _layout_lab_panes(self) -> None:
        super()._layout_lab_panes()
        self._sync_skill_stop()

    def _sync_skill_stop(self) -> None:
        """Show a fallback only when the local skill Stop is unreachable."""
        if self._skill_eval_cancel is None:
            return
        reachable = any(body.display for body in self.query("#lab-body")) and any(
            not item.disabled and item.display
            for item in self.query("#skill-eval-cancel, #skill-eval-detail-stop")
        )
        # A run can settle while the screen is being removed, after its
        # children are gone. Never let that raise out of the worker.
        for stop in self.query("#evals-cancel-bench-run").results(Button):
            stop.label = f"Stop skill run · {escape_markup(self._skill_progress)} · stay in Evals"
            stop.display = not reachable

    @on(LibraryRail.SampleBenchRequested)
    async def _on_sample_bench_requested(
        self, event: LibraryRail.SampleBenchRequested
    ) -> None:
        """Review the one-click sample. Nothing is written until it is accepted.

        ``_review_execution`` refuses while any run is in flight, and again
        when the dialog closes: each run kind has its own ``exclusive`` worker
        group, so nothing else stops two of them overlapping (PR #1113). It
        also snapshots the selection the finished run may replace.
        """
        event.stop()
        await self._review_execution()

    @on(Button.Pressed, "#evals-review-sample")
    async def _review_empty_sample(self, event: Button.Pressed) -> None:
        event.stop()
        await self._review_execution()

    @on(Button.Pressed, "#evals-empty-dataset")
    def _create_empty_dataset(self, event: Button.Pressed) -> None:
        event.stop()
        self.query_one(LibraryRail)._create_new_dataset()

    @on(Button.Pressed, "#evals-quick-skill")
    def _create_quick_skill(self, event: Button.Pressed) -> None:
        event.stop()
        self._create_skill_draft(SkillEvalDepth.QUICK)

    async def _read_review(
        self, app_config: dict, task_id: str
    ) -> sample_bench.ExecutionReview:
        args = (self._view_model, app_config, task_id)
        db = self._view_model.db
        # EvalsDB connections are thread-local. An in-memory store exists
        # only on its owning thread; persistent stores can load big snapshots
        # on a worker without blocking keyboard input.
        if db is None or str(db.db_path) == ":memory:":
            return sample_bench.execution_review(*args)
        return await asyncio.to_thread(sample_bench.execution_review, *args)

    async def _review_execution(self, task_id: str = "") -> None:
        """Review persisted inputs before any sample writes or network work."""
        if self._any_run_in_flight():
            return
        try:
            review = await self._read_review(self._current_app_config(), task_id)
        except Exception as exc:
            # This runs in a message handler, where an unhandled storage
            # error (a locked or damaged database) would close the app.
            self.app_instance.notify(
                f"Could not review the bench: {exc}", severity="error", markup=False
            )
            return

        # The read may have left the loop. Ignore a second press that queued
        # behind it, and never raise the dialog over another screen or bench.
        if self.app.screen is not self or (
            task_id and self._selection != EvalsSelection(kind="bench", id=task_id)
        ):
            return

        def launch(approved: bool | None) -> None:
            if self._any_run_in_flight():
                return
            if not approved:
                if review.duplicate:
                    self.show_lab_task()
                    for picker in self.query("#evals-bench-add-target"):
                        picker.focus()
                return
            if task_id and self._selection != EvalsSelection(kind="bench", id=task_id):
                return
            self._approved_execution = review
            if task_id:
                self._bench_run_task_id = task_id
                self.run_exclusive_worker(
                    self._run_bench_worker, group="evals-run-bench"
                )
            else:
                self._sample_bench_launch_selection = self._selection
                self.run_exclusive_worker(
                    self._create_sample_bench_worker,
                    group="evals-sample-bench",
                )

        if not review.requires_choice:
            launch(True)
            return
        self.app.push_screen(
            ConfirmationDialog(
                title="Review saved comparison" if task_id else "Review sample",
                message=review.text,
                confirm_label=review.confirm_label,
                cancel_label="Change target" if review.duplicate else "Back",
            ),
            launch,
        )

    async def _validate_execution(self, app_config: dict, task_id: str = "") -> None:
        approved = self._approved_execution
        self._approved_execution = None
        # Fail closed: a launch path that skipped the review must not run.
        if approved is None or approved != await self._read_review(app_config, task_id):
            raise RuntimeError("Inputs or route changed. Review the run again.")

    def compose_lab_actions(self) -> ComposeResult:
        """Keep one Stop control outside the panes throughout selection changes."""
        cancel = Button("Stop run", id="evals-cancel-bench-run", compact=True)
        cancel.display = (
            self._bench_run_running
            or self._character_bench_run_running
            or self._sample_bench_running
        )
        yield cancel
        results = Button(
            "Review partial results", id="evals-partial-results", compact=True
        )
        results.display = False
        yield results

    def _show_run_progress(self, button: Button, done: int, total: int) -> None:
        self._last_run_progress = f"{done}/{total}" if total else "Starting"
        unit = "conversations" if self._character_bench_run_running else "cells"
        button.label = (
            f"Stop run · {escape_markup(self._last_run_progress)} · "
            f"keeps completed {escape_markup(unit)} · stay in Evals"
        )
        button.display = True
        for results in self.query("#evals-partial-results"):
            results.display = False
        for review in self.query("#evals-review-sample"):
            review.disabled = True

    def _settle_run(
        self,
        group_id: str | None,
        task_id: str,
        launch: EvalsSelection,
        finished: str = "Bench run finished",
        cancelled: str = "Bench run cancelled",
    ) -> None:
        """Report a settled run and open it, unless the user moved elsewhere.

        Args:
            group_id: The run's group, or None when it failed.
            task_id: The bench that ran.
            launch: Selection at the time the run was started.
            finished: Toast for a complete run, without the full stop.
            cancelled: Toast for a stopped run, without the full stop.
        """
        if group_id is None:
            # A failure never selects, so clear the rail's in-flight row here.
            self._refresh_rail_for_settled_run()
            for review in self.query("#evals-review-sample"):
                review.disabled = False
            return
        # The stored status, not the cancel token: Stop during the last cell
        # comes too late and the run is complete.
        stopped = any(
            run["status"] == "cancelled"
            for run in self._view_model.db.list_runs(run_group_id=group_id)
        )
        outcome = cancelled if stopped else finished
        stay = not self._selection_unmoved_since_launch(launch, task_id)
        self.app_instance.notify(
            f"{outcome} — see the Runs section." if stay else f"{outcome}.",
            severity="information",
            markup=False,
        )
        if stay:
            if stopped:
                self._offer_partial_results(group_id)
            self._refresh_rail_for_settled_run()
        else:
            self.select(kind="run_group", id=group_id)
            self.show_lab_task()

    def _hide_opened_partial_results(self) -> None:
        """Drop the shortcut once its run is the one on screen."""
        if self._partial_group_id and self._selection == EvalsSelection(
            kind="run_group", id=self._partial_group_id
        ):
            for button in self.query("#evals-partial-results"):
                button.display = False

    def _compose_execution_preview(self, task_id: str) -> ComposeResult:
        """Name the models, size and destination beside Run."""
        cfg = self._current_app_config()
        try:
            preview = sample_bench.execution_preview(self._view_model, cfg, task_id)
        except Exception:
            # The pane must still compose; Run reports the actual problem.
            preview = "Preview unavailable. Run shows the reason."
        yield Static(preview, id="evals-execution-preview", markup=False)

    def _offer_partial_results(self, group_id: str) -> None:
        self._partial_group_id = group_id
        count = self._last_run_progress
        if count == "Starting":
            count = "stopped before progress"
        for button in self.query("#evals-partial-results").results(Button):
            button.label = f"Review partial results · {escape_markup(str(count))}"
            button.display = True

    @on(Button.Pressed, "#evals-partial-results")
    def _review_partial_results(self, event: Button.Pressed) -> None:
        event.stop()
        event.button.display = False
        self.select(kind="run_group", id=self._partial_group_id)
        self.show_lab_task()

    def _compose_empty_library(self) -> ComposeResult:
        """Offer the first useful evaluation without starting it."""
        cfg = self._current_app_config()
        if sample_bench.provider_is_configured(self._view_model, cfg):
            try:
                preview = sample_bench.execution_review(self._view_model, cfg)
            except Exception:
                yield Static("Check the sample target in Settings.", markup=False)
            else:
                yield Button(
                    "Review sample",
                    id="evals-review-sample",
                    compact=True,
                    disabled=self._any_run_in_flight(),
                )
                yield Static(preview.text, id="evals-detail-empty", markup=False)
        else:
            yield Static(
                "Configure llama.cpp in Settings for a word comparison.",
                id="evals-detail-empty",
                markup=False,
            )
        yield Button("Create empty dataset", id="evals-empty-dataset", compact=True)
        yield Button(
            "Check a skill · Quick · 0 calls", id="evals-quick-skill", compact=True
        )
        yield Static("For character tests, import probes from Catalog first.")
