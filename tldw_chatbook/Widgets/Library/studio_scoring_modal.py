"""Preview, launch and inspect a held-out bootstrap comparison in Prompt Studio."""

from __future__ import annotations

from uuid import uuid4

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    Input,
    Label,
    Select,
    SelectionList,
    Static,
)

from ...tldw_api.prompt_studio_schemas import (
    PromptStudioHeldOutReport,
    PromptStudioAblationPreviewRequest,
    PromptStudioAblationReport,
)
from .studio_ablation import PROTOCOL, ablation_report_text
from .studio_launch import AblationLaunch
from .studio_inspection import AblationInspection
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
        rewrite_prompt_id: int | None = None,
    ):
        super().__init__(service, account)
        self.project_id = project_id
        self.prompt_id = prompt_id
        self.provider = provider
        self.model = model
        self.preview_request = None
        self.launch_key = None
        self.optimization_id = None
        self.report_options: list[tuple[Text, int]] = []
        self.rewrite_prompt_id = rewrite_prompt_id
        self.chosen_original: int | None = None
        self.experiment = (
            AblationLaunch(self) if rewrite_prompt_id is not None else None
        )
        self.inspection = AblationInspection(self)
        self.report_generation = 0
        self.four_way: dict | None = None
        self.pair_generation = 0

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            if self.experiment:
                yield Label(
                    f"Compare rewrite and examples · original #{self.prompt_id} · rewrite #{self.rewrite_prompt_id}"
                )
                yield from self.experiment.controls()
            else:
                yield Label(
                    f"Score on held-out cases · baseline version #{self.prompt_id}"
                )
            yield SelectionList[int](id="cases")
            yield Input(self.provider, placeholder="Provider", id="score-provider")
            yield Input(self.model, placeholder="Model", id="score-model")
            if self.experiment:
                yield Label("Maximum examples · 1–20")
                yield Input("3", type="integer", id="example-limit")
            yield Label("Metric · aggregate score")
            yield Button("Preview split", id="preview")
            yield Static("", id="split", markup=False)
            if self.experiment:
                with Collapsible(
                    title="Review example inputs and answers",
                    collapsed=False,
                    id="example-review",
                ):
                    examples = Static(
                        "", markup=False, id="examples", classes="library-studio-answer"
                    )
                    examples.can_focus = True
                    yield examples
                yield Checkbox(
                    "Approve these examples for this run",
                    disabled=True,
                    id="approve-examples",
                )
            yield Button(
                "Run four variants" if self.experiment else "Launch scored comparison",
                disabled=True,
                id="launch",
            )
            yield Static("", id="feedback", markup=False)
            yield Select(
                [], prompt="Reopen project bootstrap report", id="saved-reports"
            )
            yield Button("Refresh report", disabled=True, id="refresh-report")
            report = Static(
                "", id="report", markup=False, classes="library-studio-summary"
            )
            report.can_focus = True
            yield report
            yield from self.inspection.controls()
            yield Select([], prompt="Inspect a saved side’s output", id="pair-run")
            yield Static("", id="pair-output", markup=False)
            yield Button("Back to versions", id="close")

    def on_mount(self) -> None:
        super().on_mount()
        if self.experiment:
            self.run_worker(self.experiment.restore())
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
                        Text(
                            f"#{r['id']} · {r.get('name') or r.get('description') or 'Case'}"
                        ),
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
                if self.optimization_id is None:
                    self.feedback("Could not load previous project reports.")
                else:
                    self.notify(
                        "Could not refresh the project report list.", severity="warning"
                    )
            return
        if self.active():
            self.report_options = [
                (
                    Text(
                        f"#{r['id']} · {r.get('name') or 'Bootstrap'} · {r.get('status', '')}"
                    ),
                    r["id"],
                )
                for r in rows
                if r.get("optimizer_type") == "bootstrap"
            ]
            self.sync_reports()

    def sync_reports(self) -> None:
        """Pin an accepted job even if list refresh is slow, stale or unavailable."""
        reports = self.query_one_optional("#saved-reports", Select)
        if reports is None:
            return
        options = list(self.report_options)
        current = self.optimization_id
        if current is not None and all(value != current for _, value in options):
            options.insert(0, (Text(f"#{current} · Bootstrap"), current))
        with self.prevent(Select.Changed):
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
        if self.experiment:
            try:
                return PromptStudioAblationPreviewRequest.model_validate(
                    {
                        "project_id": self.project_id,
                        "initial_prompt_id": self.prompt_id,
                        "rewrite_prompt_id": self.rewrite_prompt_id,
                        "test_case_ids": sorted(ids),
                        "max_examples": int(
                            self.query_one("#example-limit", Input).value
                        ),
                        "target_metric": "aggregate_score",
                        "model_config": {"provider": provider.lower(), "model": model},
                    }
                ).model_dump(mode="json", by_alias=True, exclude_none=True)
            except ValueError:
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
        feedback = self.query_one_optional("#feedback", Static)
        if feedback and str(feedback.content) == "Checking the split…":
            self.feedback("")
        if self.experiment:
            self.update_text("#examples", "")
            approved = self.query_one_optional("#approve-examples", Checkbox)
            if approved:
                approved.value = False
                approved.disabled = True

    @on(Button.Pressed, "#preview")
    def preview(self) -> None:
        if not self.active():
            return
        self.reset_preview()
        request = self.request()
        if request is None:
            self.feedback(
                "Choose cases, a provider, a model and a limit from 1 to 20."
                if self.experiment
                else "Select cases and enter both a provider and a model."
            )
            return
        self.feedback("Checking the split…")
        if self.experiment:
            self.run_worker(
                self.experiment.preview(request, self.generation),
                exclusive=True,
                group="studio-preview",
            )
        else:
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

    @on(Checkbox.Changed, "#approve-examples")
    def approve(self) -> None:
        if self.experiment:
            self.experiment.sync()

    @on(Button.Pressed, "#check-recovery")
    def reconnect(self) -> None:
        self.run_worker(self.experiment.restore())

    @on(Button.Pressed, "#retry-same")
    def retry_same(self) -> None:
        self.experiment.start(retry=True)

    @on(Button.Pressed, "#discard-request")
    async def discard(self) -> None:
        await self.experiment.discard()

    @on(Button.Pressed, "#launch")
    async def launch(self) -> None:
        if self.experiment:
            self.experiment.start()
            return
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
            response = getattr(exc, "response_data", None)
            detail = response.get("detail") if isinstance(response, dict) else None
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
            self.accepted(opt_id, accepted.get("job_id"))

    def accepted(self, opt_id: int, job_id: str | None) -> None:
        """Pin the accepted ID even if the new job is not listed yet."""
        self.optimization_id = opt_id
        self.sync_reports()
        self.preview_request = None
        self.launch_key = None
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
        self.refresh_report()

    @on(Button.Pressed, "#refresh-report")
    def refresh_report(self) -> None:
        if not self.active():
            return
        self.report_generation += 1
        self.pair_generation += 1
        self.four_way = None
        self.inspection.reset()
        picker = self.query_one("#pair-run", Select)
        picker.set_options([])
        picker.display = False
        self.update_text("#pair-output", "")
        self.update_text("#report", "Loading report…" if self.optimization_id else "")
        if self.optimization_id:
            self.run_worker(
                self.fetch_report(self.optimization_id, self.report_generation),
                group="report",
                exclusive=True,
            )

    async def fetch_report(self, opt_id: int, generation: int) -> None:
        try:
            record = await self.service.get_optimization(opt_id)
            held = (record.get("final_metrics") or {}).get("held_out") or {}
            if held.get("protocol") == PROTOCOL:
                if (
                    record.get("id") != opt_id
                    or record.get("project_id") != self.project_id
                    or not record.get("uuid")
                    or record.get("status")
                    not in {
                        "pending",
                        "running",
                        "queued",
                        "completed",
                        "failed",
                        "cancelled",
                    }
                    or record.get("initial_prompt_id") != held.get("initial_prompt_id")
                    or (
                        record["status"] != "completed"
                        and held.get("recommended_prompt_id")
                        != held.get("initial_prompt_id")
                    )
                ):
                    raise ValueError("Unexpected experiment")
                checked = PromptStudioAblationReport.model_validate(held).model_dump(
                    by_alias=True
                )
                record = {**record, "final_metrics": {"held_out": checked}}
                if (
                    self.active()
                    and generation == self.report_generation
                    and self.optimization_id == opt_id
                ):
                    self.inspection.show(record)
                    self.four_way = record
                    self.render_summary()
                return
            text, runs = report_text(record)
        except Exception:
            text, runs = (
                "Could not load a verified comparison report. Check access and server support.",
                [],
            )
        if (
            self.active()
            and generation == self.report_generation
            and self.optimization_id == opt_id
        ):
            self.update_text("#report", text)
            picker = self.query_one_optional("#pair-run", Select)
            if picker is not None:
                picker.set_options(runs)
                picker.display = bool(runs)

    def on_resize(self, event: events.Resize) -> None:
        self.call_after_refresh(self.render_summary)

    def render_summary(self) -> None:
        if self.four_way:
            widget = self.query_one_optional("#report", Static)
            if widget:
                text, _ = ablation_report_text(
                    self.four_way, wide=widget.content_size.width >= 110
                )
                widget.update(text)

    @on(Select.Changed, "#held-case")
    def inspect_case(self, event: Select.Changed) -> None:
        self.inspection.select_case(event)

    @on(Button.Pressed, "#use-version")
    def choose_version(self) -> None:
        self.inspection.choose()

    @on(Button.Pressed, "#cancel-experiment")
    def cancel_experiment(self) -> None:
        self.inspection.cancel()

    @on(Select.Changed, "#pair-run")
    async def open_run(self, event: Select.Changed) -> None:
        run_id = self.selection("pair-run")
        if event.value != event.select.value or not self.active():
            return
        self.pair_generation += 1
        generation = self.pair_generation
        self.update_text("#pair-output", "" if run_id is None else "Loading run…")
        if run_id is None:
            return
        try:
            detail = run_text(await self.service.get_test_run(run_id))
        except Exception:
            detail = "Could not open this saved run."
        if (
            self.active()
            and generation == self.pair_generation
            and run_id == self.selection("pair-run")
        ):
            self.update_text("#pair-output", detail)
