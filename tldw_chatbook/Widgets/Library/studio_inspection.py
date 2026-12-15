"""Inspect saved Studio experiments without applying a recommendation automatically."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Button, Collapsible, Select, Static

from ...tldw_api.prompt_studio_schemas import PromptStudioAblationReport
from .studio_ablation import LABELS, answer_text, cell_summary, examples_text

if TYPE_CHECKING:
    from .studio_scoring_modal import StudioScoringDialog


class AblationInspection:
    """Keep case reads and explicit choices scoped to a single authorized report."""

    def __init__(self, view: StudioScoringDialog) -> None:
        self.view = view
        self.case_generation = 0
        self.cancelling: set[int] = set()

    def controls(self) -> ComposeResult:
        """Stack keyboard-accessible answers below the measured summary."""
        with Vertical(
            id="four-way-results",
            classes="library-studio-inspection library-studio-hidden",
        ):
            yield Button("Cancel experiment", id="cancel-experiment", disabled=True)
            with Collapsible(title="Saved training examples", id="saved-examples"):
                yield Static("", id="saved-examples-text", markup=False)
            yield Select([], prompt="Inspect a held-out case", id="held-case")
            for role in LABELS:
                answer = Static(
                    "",
                    id=f"output-{role}",
                    classes="library-studio-answer",
                    markup=False,
                )
                answer.display = False
                answer.can_focus = True
                yield answer
            yield Select([], prompt="Choose a saved version", id="chosen-version")
            yield Button("Use this version", id="use-version", disabled=True)

    def reset(self) -> None:
        """Remove private data and invalidate outstanding reads, including same-ID refreshes."""
        view = self.view
        self.case_generation += 1
        view.query_one("#four-way-results").add_class("library-studio-hidden")
        view.query_one("#saved-examples", Collapsible).collapsed = True
        view.update_text("#saved-examples-text", "")
        for picker in ("held-case", "chosen-version"):
            view.query_one(f"#{picker}", Select).set_options([])
        self._clear_answers()

    def _clear_answers(self) -> None:
        for role in LABELS:
            answer = self.view.query_one(f"#output-{role}", Static)
            answer.update("")
            answer.display = False

    def show(self, record: dict) -> None:
        """Populate the controls from verified detail without preselecting the winner."""
        view = self.view
        held = record["final_metrics"]["held_out"]
        view.update_text("#saved-examples-text", examples_text(held))
        view.query_one("#held-case", Select).set_options(
            [
                (Text(f"Case #{row['case_id']} · {row['grader']}"), row["case_id"])
                for row in held["rows"]
            ]
        )
        variants = held["variants"]
        options = [
            (f"{LABELS[role]} #{item['prompt_id']}", item["prompt_id"])
            for role, item in variants.items()
            if item["available"] and variants["original"]["available"]
        ]
        picker = view.query_one("#chosen-version", Select)
        picker.set_options(options)
        picker.disabled = view.query_one("#use-version", Button).disabled = not options
        cancel = view.query_one("#cancel-experiment", Button)
        cancel.disabled = (
            record["status"] not in ("pending", "queued", "running")
            or record["id"] in self.cancelling
        )
        view.query_one("#four-way-results").remove_class("library-studio-hidden")

    def _current(self, record: dict) -> bool:
        """A refresh replaces the report object even when reopening the same ID."""
        view = self.view
        return (
            view.four_way is record
            and view.optimization_id == record["id"]
            and view.active()
        )

    def select_case(self, event: Select.Changed) -> None:
        """Clear all answers before starting any new reads."""
        view = self.view
        record = view.four_way
        if not record or event.value != event.select.value or not self._current(record):
            return
        self.case_generation += 1
        case = view.selection("held-case")
        rows = record["final_metrics"]["held_out"]["rows"]
        row = next((r for r in rows if r["case_id"] == case), None)
        if row is None:
            self._clear_answers()
            return
        for role, cell in row["cells"].items():
            summary = cell_summary(role, cell)
            run_id = cell["run_id"]
            message = "Loading output…" if run_id else "Output unavailable"
            answer = view.query_one(f"#output-{role}", Static)
            answer.update(f"{summary}\n{message}")
            answer.display = True
        for role, cell in row["cells"].items():
            if run_id := cell["run_id"]:
                view.run_worker(
                    self._read_answer(record, row, role, run_id, self.case_generation),
                    group=f"studio-output-{role}",
                    exclusive=True,
                )

    async def _read_answer(
        self, record: dict, row: dict, role: str, run_id: int, generation: int
    ) -> None:
        view = self.view

        def current() -> bool:
            return (
                self._current(record)
                and self.case_generation == generation
                and view.selection("held-case") == row["case_id"]
                and row["cells"][role]["run_id"] == run_id
            )

        if not current():
            return
        try:
            run = await view.service.get_test_run(run_id)
            text = answer_text(record, row, role, run)
        except Exception:
            text = "Output unavailable"
        if current():
            summary = cell_summary(role, row["cells"][role])
            view.update_text(f"#output-{role}", f"{summary}\n{text}")

    def choose(self) -> None:
        """Require a separate choice, then revalidate it before leaving the dialog."""
        view = self.view
        record = view.four_way
        button = view.query_one("#use-version", Button)
        if button.disabled or not record or not self._current(record):
            return
        chosen = view.selection("chosen-version")
        if chosen is None:
            view.feedback("Choose a saved version first.")
            view.query_one("#chosen-version").focus()
            return
        button.disabled = True
        view.query_one("#chosen-version", Select).disabled = True
        view.run_worker(
            self._verify_choice(record, chosen),
            group="studio-verify-version",
            exclusive=True,
        )

    async def _verify_choice(self, record: dict, chosen: int) -> None:
        view = self.view
        if not self._current(record):
            return
        held = record["final_metrics"]["held_out"]
        try:
            latest = await view.service.get_optimization(record["id"])
            fresh = PromptStudioAblationReport.model_validate(
                latest["final_metrics"]["held_out"]
            )
            role = next(
                k
                for k, v in held["variants"].items()
                if v["prompt_id"] == chosen and v["available"]
            )
            variant = getattr(fresh.variants, role)
            valid = (
                latest["id"] == record["id"]
                and latest["uuid"] == record["uuid"]
                and latest["project_id"] == view.project_id
                and fresh.digest == held["digest"]
                and fresh.examples_digest == held["examples_digest"]
                and fresh.initial_prompt_id == held["initial_prompt_id"]
                and fresh.rewrite_prompt_id == held["rewrite_prompt_id"]
                and fresh.variants.original.available
                and variant.prompt_id == chosen
                and variant.available
            )
        except Exception:
            valid = False
        if not self._current(record):
            return
        if not valid or view.selection("chosen-version") != chosen:
            view.feedback(
                "Could not verify the version or its original. Refresh the report before choosing."
            )
            refresh = view.query_one_optional("#refresh-report", Button)
            if refresh is not None:
                refresh.focus()
            return
        view.chosen_original = held["initial_prompt_id"]
        view.dismiss(chosen)

    def cancel(self) -> None:
        """Issue at most one outstanding cancellation per optimization."""
        view = self.view
        record = view.four_way
        button = view.query_one("#cancel-experiment", Button)
        if button.disabled or not record or not self._current(record):
            return
        button.disabled = True
        self.cancelling.add(record["id"])
        view.run_worker(self._request_stop(record))

    async def _request_stop(self, record: dict) -> None:
        view = self.view
        try:
            if not self._current(record):
                return
            await view.service.cancel_optimization(record["id"])
            message = "Cancellation requested. Check the refreshed status."
        except Exception:
            message = "Cancellation could not be confirmed. Check the refreshed status."
        finally:
            self.cancelling.discard(record["id"])
        # A manual refresh may have replaced the report while the stop was in flight.
        # Re-read that same experiment without applying obsolete feedback to a new view.
        if view.optimization_id != record["id"] or not view.active():
            return
        current = view.four_way
        if current is record:
            view.feedback(message)
        if current is None or current["uuid"] == record["uuid"]:
            view.refresh_report()
