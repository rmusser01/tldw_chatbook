"""Reviewed family cases, version-specific reruns, and authorized run details."""

from __future__ import annotations

import json

from textual import on
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Button, Input, Label, Select, Static

from .studio_compare_modal import StudioDialog


def run_text(row: dict) -> str:
    scores = row.get("scores") or {}
    score = scores.get("aggregate_score")
    outcome = scores.get("outcome")
    if outcome == "human_review":
        grade = "Human review · no automatic score"
    elif score is not None:
        grade = f"{outcome or 'Graded'} · score {score}"
    else:
        grade = outcome or "No recorded grade"
    answer = row.get("actual") or row.get("outputs") or {}
    return f"Run #{row['id']} · {grade}\n{answer.get('response', answer.get('response_preview', ''))}"


class FamilyCaseDialog(StudioDialog):
    def __init__(
        self,
        service,
        account,
        project_id: int,
        prompt_id: int,
        *,
        provider: str,
        model: str,
    ):
        super().__init__(service, account)
        self.project_id = project_id
        self.prompt_id = prompt_id
        self.provider = provider
        self.model = model
        self.last_run = None
        self.detail_run_id = None

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Label(f"Family regression cases · rerun on version #{self.prompt_id}")
            yield Select([], prompt="Choose reviewed case", id="case")
            yield Static("", id="evidence", markup=False)
            yield Input(self.provider, placeholder="Provider", id="case-provider")
            yield Input(self.model, placeholder="Model", id="case-model")
            yield Button("Run case on this version", disabled=True, id="rerun")
            yield Static("", id="feedback", markup=False)
            yield Button("Open saved run", disabled=True, id="run-history")
            yield Button(
                "Browse previous case runs", disabled=True, id="browse-history"
            )
            yield Select([], prompt="Choose previous run", id="prior-run")
            yield Static("", id="run-detail", markup=False)
            yield Button("Back to versions", id="close")

    def on_mount(self) -> None:
        super().on_mount()
        self.run_worker(self.load_cases())

    async def load_cases(self) -> None:
        try:
            rows, _ = await self.pages(
                self.service.list_test_cases,
                self.project_id,
                family_prompt_id=self.prompt_id,
            )
        except Exception:
            if self.active():
                self.feedback("Could not load this version’s family cases.")
            return
        if self.active():
            picker = self.query_one_optional("#case", Select)
            if picker is None:
                return
            picker.set_options(
                [
                    (
                        f"#{r['id']} · {r.get('name') or r.get('description') or 'Reviewed case'}",
                        r["id"],
                    )
                    for r in rows
                ]
            )
            if not rows:
                self.feedback("No reviewed cases in this family.")

    @on(Select.Changed, "#case")
    def choose_case(self, event: Select.Changed) -> None:
        case_id = self.selection("case")
        if event.value != event.select.value or not self.active():
            return
        self.generation += 1
        self.last_run = None
        self.detail_run_id = None
        self.feedback("")
        self.query_one("#run-history", Button).disabled = True
        self.query_one("#rerun", Button).disabled = True
        self.query_one("#browse-history", Button).disabled = True
        self.query_one("#prior-run", Select).set_options([])
        self.query_one("#run-detail", Static).update("")
        if case_id is None:
            self.query_one("#evidence", Static).update("")
            return
        self.query_one("#evidence", Static).update("Loading evidence…")
        self.run_worker(self.load_case(case_id, self.generation))

    async def load_case(self, case_id: int, generation: int) -> None:
        try:
            row = await self.service.get_test_case(case_id)
            capture = row["review_capture"]
            evidence = (
                f"Observed on version #{capture['source_prompt_id']}\n"
                f"Original input: {json.dumps(capture['run_inputs'], ensure_ascii=False)}\n"
                f"Observed answer: {capture['observed_output']}\n"
                f"Test input: {json.dumps(row['inputs'], ensure_ascii=False)}\n"
                f"Reviewer note: {row.get('description') or '—'}\n"
                f"Grading: {capture['grading_mode']}"
            )
            expected = (row.get("expected_outputs") or {}).get("response")
            if expected is not None:
                evidence += f"\nExpected answer: {expected}"
        except Exception:
            if self.active(generation):
                self.update_text(
                    "#evidence", "Could not read this case’s reviewed evidence."
                )
            return
        if self.active(generation):
            self.update_text("#evidence", evidence)
            self.query("#rerun").set(disabled=False)
            self.query("#browse-history").set(disabled=False)

    @on(Button.Pressed, "#rerun")
    def rerun(self) -> None:
        case_id = self.selection("case")
        if case_id is None or not self.active():
            return
        provider = self.query_one("#case-provider", Input).value.strip()
        model = self.query_one("#case-model", Input).value.strip()
        if not provider or not model:
            self.feedback("Enter both a provider and a model.")
            return
        request = {
            "project_id": self.project_id,
            "prompt_id": self.prompt_id,
            "test_case_ids": [case_id],
            "model": model,
            "provider": provider,
        }
        self.query_one("#rerun", Button).disabled = True
        self.feedback("Running saved case…")
        self.run_worker(self.run_case(request, self.generation))

    async def run_case(self, request: dict, generation: int) -> None:
        if not self.active(generation):
            return
        try:
            result = await self.service.run_test_cases(request)
            row = result["results"][0]
            summary = run_text(row)
        except Exception:
            if self.active(generation):
                self.feedback(
                    "Could not run this case. Check the selected version and model."
                )
        else:
            if self.active(generation):
                self.last_run = row["id"]
                self.feedback(summary)
                self.query("#run-history").set(disabled=self.last_run is None)
        finally:
            if self.active(generation):
                self.query("#rerun").set(disabled=False)

    @on(Button.Pressed, "#browse-history")
    async def browse_history(self) -> None:
        generation = self.generation
        case_id = self.selection("case")
        try:
            rows, _ = await self.pages(self.service.list_test_runs, self.project_id)
        except Exception:
            if self.active(generation):
                self.feedback("Could not load this project’s run history.")
            return
        if self.active(generation):
            options = [
                (f"Run #{r['id']} · version #{r['prompt_id']}", r["id"])
                for r in rows
                if r.get("test_case_id") == case_id
            ]
            history = self.query_one_optional("#prior-run", Select)
            if history is None:
                return
            history.set_options(options)
            if not options:
                self.feedback("No saved runs for this case.")

    @on(Select.Changed, "#prior-run")
    def choose_run(self, event: Select.Changed) -> None:
        if event.value == event.select.value and self.active():
            self.display_run(self.selection("prior-run"))

    @on(Button.Pressed, "#run-history")
    def open_history(self) -> None:
        if self.last_run and self.active():
            self.display_run(self.last_run)

    def display_run(self, run_id: int | None) -> None:
        self.detail_run_id = run_id
        self.query_one("#run-detail", Static).update(
            "" if run_id is None else "Loading run…"
        )
        if run_id is not None:
            self.run_worker(
                self.show_run(run_id, self.generation),
                group="run-detail",
                exclusive=True,
            )

    async def show_run(self, run_id: int, generation: int) -> None:
        try:
            row = await self.service.get_test_run(run_id)
            text = run_text(row)
        except Exception:
            text = "Could not open this saved run."
        if self.active(generation) and self.detail_run_id == run_id:
            self.update_text("#run-detail", text)
