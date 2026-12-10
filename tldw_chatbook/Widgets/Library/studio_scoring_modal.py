"""Preview, launch and inspect a held-out bootstrap comparison in Prompt Studio."""

from __future__ import annotations

from uuid import uuid4

from textual import on
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Button, Input, Label, Select, SelectionList, Static

from ...tldw_api.prompt_studio_schemas import PromptStudioHeldOutReport
from .studio_case_views import run_text
from .studio_compare_modal import StudioDialog


def preview_text(preview: dict) -> str:
    def ids(values: list[int]) -> str:
        return ", ".join(map(str, values)) or "none"

    model = preview["model_config"]
    lines = [
        f"{preview['target_metric']} · {model.get('provider', '')} / {model.get('model', '')}",
        f"{preview['raw_count']} selected cases · {preview['eligible_count']} eligible input groups",
        f"Training: {ids(preview['training_ids'])}",
        f"Held out: {ids(preview['held_out_ids'])}",
    ]
    for rep, aliases in preview["aliases"].items():
        lines.append(f"Case #{rep} also represents: {ids(aliases)}")
    for item in preview["exclusions"]:
        lines.append(f"Excluded #{item['case_id']} · {item['reason']}")
    if not preview["ready"]:
        lines.append("Launch requires at least three distinct eligible input groups.")
    return "\n".join(lines)


def report_text(record: dict) -> tuple[str, list]:
    held = (record.get("final_metrics") or {}).get("held_out") or {}
    status = record.get("status", "unknown")
    if held.get("protocol") != "bootstrap_holdout_v1":
        if status in ("pending", "running", "queued"):
            return f"Optimization {status}. Refresh to read the measured report.", []
        return "Unverified · this optimization has no held-out split provenance.", []

    report = PromptStudioHeldOutReport.model_validate(held)
    model = report.model_configuration
    lines = [
        f"{report.graded_pair_count} of {report.held_out_count} pairs graded · {report.eligible_count} eligible groups",
        f"Gained {report.gained} · regressed {report.regressed} · unchanged {report.unchanged} · incomplete {report.incomplete}",
        f"Failed sides {report.failed_side_count} · not run {report.not_run_side_count}",
        f"Metric {report.target_metric or '—'} · {model.get('provider', '—')} / {model.get('model', '—')}",
    ]
    if report.baseline_mean is not None and report.candidate_mean is not None:
        lines.append(
            f"Mean score · baseline {report.baseline_mean:.3g} · candidate {report.candidate_mean:.3g}"
        )
    if report.recommended_prompt_id is not None:
        lines.append(
            f"Recommended version #{report.recommended_prompt_id} on {report.held_out_count} held-out cases"
            f" · {report.decision_reason or 'decision pending'}"
        )
    runs = []
    for pair in report.pairs:
        lines.append(f"Case #{pair.case_id} · {pair.grader}")
        for side, result in (
            ("Baseline", pair.baseline),
            ("Candidate", pair.candidate),
        ):
            details = [side, result.outcome]
            if result.score is not None:
                details.append(f"score {result.score:g}")
            if result.reason:
                details.append(result.reason)
            if result.run_id is not None:
                details.append(f"run #{result.run_id}")
                runs.append(
                    (
                        f"Case #{pair.case_id} · {side} · run #{result.run_id}",
                        result.run_id,
                    )
                )
            lines.append(" · ".join(details))
    return "\n".join(lines), runs


class StudioScoringDialog(StudioDialog):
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
        self.preview_request = None
        self.launch_key = None
        self.optimization_id = None

    DEFAULT_CSS = """StudioScoringDialog SelectionList { height: 8; }"""

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Label(f"Score on held-out cases · baseline version #{self.prompt_id}")
            yield SelectionList[int](id="cases")
            yield Input(self.provider, placeholder="Provider", id="score-provider")
            yield Input(self.model, placeholder="Model", id="score-model")
            yield Label("Metric · aggregate score")
            yield Button("Preview split", id="preview")
            yield Static("", id="split", markup=False)
            yield Button("Launch scored comparison", disabled=True, id="launch")
            yield Static("", id="feedback", markup=False)
            yield Select(
                [], prompt="Reopen project bootstrap report", id="saved-reports"
            )
            yield Button("Refresh report", disabled=True, id="refresh-report")
            yield Static("", id="report", markup=False)
            yield Select([], prompt="Inspect a saved side’s output", id="pair-run")
            yield Static("", id="pair-output", markup=False)
            yield Button("Back to versions", id="close")

    def on_mount(self) -> None:
        super().on_mount()
        self.run_worker(self.load_cases())
        self.run_worker(self.load_reports())

    async def load_cases(self) -> None:
        try:
            rows, _ = await self.pages(self.service.list_test_cases, self.project_id)
        except Exception:
            if self.active():
                self.feedback("Could not load project cases.")
            return
        if self.active():
            cases = self.query_one_optional("#cases", SelectionList)
            if cases is None:
                return
            cases.add_options(
                [
                    (
                        f"#{r['id']} · {r.get('name') or r.get('description') or 'Case'}",
                        r["id"],
                        True,
                    )
                    for r in rows
                ]
            )

    async def load_reports(self) -> None:
        try:
            rows, _ = await self.pages(self.service.list_optimizations, self.project_id)
        except Exception:
            if self.active():
                self.feedback("Could not load previous project reports.")
            return
        if self.active():
            options = [
                (
                    f"#{r['id']} · {r.get('name') or 'Bootstrap'} · {r.get('status', '')}",
                    r["id"],
                )
                for r in rows
                if r.get("optimizer_type") == "bootstrap"
            ]
            # The receipt may arrive before the new job appears in the list.
            current = self.optimization_id
            if current is not None and all(value != current for _, value in options):
                options.insert(0, (f"#{current} · Bootstrap", current))
            reports = self.query_one_optional("#saved-reports", Select)
            if reports is None:
                return
            reports.set_options(options)
            if current is not None:
                reports.value = current

    def request(self) -> dict | None:
        cases = self.query_one_optional("#cases", SelectionList)
        model_input = self.query_one_optional("#score-model", Input)
        provider_input = self.query_one_optional("#score-provider", Input)
        if cases is None or model_input is None or provider_input is None:
            return None
        ids = cases.selected
        model = model_input.value.strip()
        provider = provider_input.value.strip()
        if not ids or not model or not provider:
            return None
        return {
            "project_id": self.project_id,
            "initial_prompt_id": self.prompt_id,
            "test_case_ids": sorted(ids),
            "optimization_config": {
                "optimizer_type": "bootstrap",
                "target_metric": "aggregate_score",
                "model_config": {"model": model, "provider": provider},
            },
        }

    @on(Input.Changed)
    @on(SelectionList.SelectedChanged, "#cases")
    def reset_preview(self) -> None:
        self.generation += 1
        self.preview_request = None
        self.launch_key = None
        self.query("#launch").set(disabled=True)
        self.update_text("#split", "")

    @on(Button.Pressed, "#preview")
    def preview(self) -> None:
        if not self.active():
            return
        self.reset_preview()
        request = self.request()
        if request is None:
            self.feedback("Select cases and enter both a provider and a model.")
            return
        self.feedback("Checking the split…")
        self.run_worker(self.fetch_preview(request, self.generation))

    async def fetch_preview(self, request: dict, generation: int) -> None:
        if not self.active(generation):
            return
        try:
            preview = await self.service.preview_bootstrap(request)
            text = preview_text(preview)
        except Exception:
            if self.active(generation):
                self.feedback("Preview unavailable. Check server support and access.")
            return
        if self.active(generation) and request == self.request():
            self.update_text("#split", text)
            self.feedback("")
            if (
                preview["ready"]
                and preview.get("digest")
                and preview["protocol"] == "bootstrap_holdout_v1"
            ):
                self.preview_request = {**request, "preview_digest": preview["digest"]}
                self.launch_key = str(uuid4())
                self.query("#launch").set(disabled=False)

    @on(Button.Pressed, "#launch")
    async def launch(self) -> None:
        request = self.preview_request
        if not self.active() or not request or not self.launch_key:
            return
        if request != {
            **(self.request() or {}),
            "preview_digest": request["preview_digest"],
        }:
            self.reset_preview()
            self.feedback("Settings changed. Preview again.")
            return
        generation = self.generation
        button = self.query_one("#launch", Button)
        button.disabled = True
        try:
            accepted = await self.service.create_optimization(
                request, idempotency_key=self.launch_key
            )
            opt_id = accepted["optimization"]["id"]
        except Exception as exc:
            if not self.active(generation):
                return
            detail = (getattr(exc, "response_data", None) or {}).get("detail", {})
            code = detail.get("code") if isinstance(detail, dict) else None
            if code in ("preview_changed", "idempotency_conflict"):
                self.reset_preview()
                self.feedback(
                    "The saved inputs or launch request changed. Preview again."
                )
            else:
                button.disabled = False
                if code == "dispatch_pending":
                    self.feedback(
                        f"Optimization #{detail.get('optimization_id')} is awaiting dispatch. Retry launch."
                    )
                else:
                    self.feedback(
                        "Launch could not be confirmed. Retry to recover the same job."
                    )
            return
        if self.active(generation):
            self.optimization_id = opt_id
            self.preview_request = None
            self.launch_key = None
            job_id = accepted.get("job_id")
            self.feedback(
                f"Optimization #{opt_id}" + (f" · job {job_id}" if job_id else "")
            )
            self.query("#refresh-report").set(disabled=False)
            self.refresh_report()
            self.run_worker(self.load_reports())

    @on(Select.Changed, "#saved-reports")
    def select_report(self, event: Select.Changed) -> None:
        if event.value != event.select.value or not self.active():
            return
        selected = self.selection("saved-reports")
        if self.optimization_id == selected:
            return
        self.optimization_id = selected
        self.query_one("#refresh-report", Button).disabled = selected is None
        if selected is None:
            self.query_one("#report", Static).update("")
            self.query_one("#pair-run", Select).set_options([])
            self.query_one("#pair-output", Static).update("")
        else:
            self.refresh_report()

    @on(Button.Pressed, "#refresh-report")
    def refresh_report(self) -> None:
        if self.optimization_id and self.active():
            picker = self.query_one_optional("#pair-run", Select)
            if picker is not None:
                picker.set_options([])
            self.update_text("#pair-output", "")
            self.update_text("#report", "Loading report…")
            self.run_worker(
                self.fetch_report(self.optimization_id), group="report", exclusive=True
            )

    async def fetch_report(self, opt_id: int) -> None:
        try:
            record = await self.service.get_optimization(opt_id)
            text, runs = report_text(record)
        except Exception:
            text, runs = "Could not load the authorized comparison report.", []
        if self.active() and opt_id == self.optimization_id:
            self.update_text("#report", text)
            picker = self.query_one_optional("#pair-run", Select)
            if picker is not None:
                picker.set_options(runs)

    @on(Select.Changed, "#pair-run")
    async def open_run(self, event: Select.Changed) -> None:
        run_id = self.selection("pair-run")
        if event.value != event.select.value or not self.active():
            return
        self.update_text("#pair-output", "" if run_id is None else "Loading run…")
        if run_id is None:
            return
        try:
            detail = run_text(await self.service.get_test_run(run_id))
        except Exception:
            detail = "Could not open this saved run."
        if self.active() and run_id == self.selection("pair-run"):
            self.update_text("#pair-output", detail)
