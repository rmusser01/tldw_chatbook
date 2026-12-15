"""Compare saved Studio versions and review one observed answer in the Library."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Select, Static, TextArea


class StudioDialog(ModalScreen):
    """Scope asynchronous results to the mounted view and active authenticated client."""

    BINDINGS = [("escape", "close", "Close")]
    CSS_PATH = str(
        Path(__file__).resolve().parents[2] / "css" / "screen_agentic_library.tcss"
    )

    def __init__(self, service: Any, account: Callable[[], object]) -> None:
        super().__init__(classes="library-studio-dialog")
        self.service = service
        self.account = account
        self.owner = account()
        self.generation = 0

    def active(self, generation: int | None = None) -> bool:
        if not self.is_attached:
            return False
        # A draft may be open while the other comparison side finishes.
        top = self.app.screen
        if top is not self and (
            self not in self.app.screen_stack or not isinstance(top, StudioDialog)
        ):
            return False
        try:
            current = self.owner is self.account()
        except Exception:
            current = False
        if not current:
            if top is self:
                self.dismiss()
                self.app.notify(
                    "The active server or account changed. Reopen Prompt Studio."
                )
            return False
        return generation is None or self.generation == generation

    def on_screen_resume(self) -> None:
        self.active()

    def on_mount(self) -> None:
        self.set_interval(1, self.active)

    def action_close(self) -> None:
        self.dismiss()

    @on(Button.Pressed, "#close")
    def close_button(self) -> None:
        self.action_close()

    def update_text(self, selector: str, message: str) -> None:
        """Render a response only while its destination is present."""
        target = self.query_one_optional(selector, Static)
        if target is not None:
            target.update(message)

    def feedback(self, message: str) -> None:
        self.update_text("#feedback", message)

    def selection(self, name: str) -> int | None:
        picker = self.query_one_optional(f"#{name}", Select)
        value = picker.value if picker is not None else None
        return value if type(value) is int else None

    def read_json(self, name: str) -> dict:
        value = json.loads(self.query_one(f"#{name}", TextArea).text)
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object")
        # Python accepts non-finite literals and overflowing exponents; HTTP JSON does not.
        json.dumps(value, allow_nan=False)
        return value

    async def pages(
        self, method: Callable, *args, guard: int | None = None, **kwargs
    ) -> tuple[list, dict]:
        """Read all authorized pages, checking ownership before each new call."""
        rows = []
        page = 1
        while self.active(guard):
            response = await method(*args, **kwargs, page=page, per_page=100)
            rows.extend(response["data"])
            metadata = response.get("metadata") or {}
            if page >= metadata.get("total_pages", 1):
                return rows, metadata
            page += 1
        return [], {}

    @staticmethod
    def version_label(row: dict) -> str:
        if row.get("experiment_variant") and row.get("experiment_uuid"):
            from .studio_ablation import LABELS

            role = LABELS.get(row["experiment_variant"], "Examples")
            return f"Experimental · {role} · #{row['id']} · {row['experiment_uuid']}"
        return f"{row['name']} · v{row['version_number']} · #{row['id']}"


class StudioCompareModal(StudioDialog):
    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 92, "library-studio-narrow")

    def __init__(self, service: Any, account: Callable[[], object]) -> None:
        super().__init__(service, account)
        self.supports_save = False
        self.picked: dict[str, int] = {}
        self.versions: dict[int, dict] = {}
        self.requests: dict[str, dict] = {}
        self.answers: dict[str, str] = {}

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Label("Prompt Studio")
            yield Select([], prompt="Choose Studio project", id="project")
            yield Select([], prompt="Choose candidate version", id="candidate")
            yield Select([], prompt="Choose baseline version", id="baseline")
            yield Label("Template variables (JSON object)")
            yield TextArea("{}", id="variables")
            yield Input(placeholder="Provider", id="provider")
            yield Input(placeholder="Model", id="model")
            yield Button("Compare · run both versions", id="compare", disabled=True)
            yield Static("", id="feedback", markup=False)
            with Horizontal(id="library-studio-answers"):
                for side in ("baseline", "candidate"):
                    with Vertical(classes="library-studio-version-result"):
                        yield Label(side.capitalize())
                        result = Static(
                            "",
                            id=f"{side}-output",
                            classes="library-studio-answer",
                            markup=False,
                        )
                        result.can_focus = True
                        yield result
                        yield Button("Retry", id=f"retry-{side}", disabled=True)
                        yield Button(
                            "Save as regression case", id=f"save-{side}", disabled=True
                        )
            yield Button(
                "Compare rewrite and examples", id="compare-examples", disabled=True
            )
            yield Button("Family regression cases", id="family-cases", disabled=True)
            yield Button("Score on held-out cases", id="score", disabled=True)
            yield Button("Close", id="close")

    def on_mount(self) -> None:
        super().on_mount()
        self.run_worker(self.load_picker("project"))

    async def load_picker(self, picker: str) -> None:
        generation = self.generation
        try:
            if picker == "project":
                rows, _ = await self.pages(self.service.list_projects, guard=generation)
            elif picker == "candidate":
                rows, _ = await self.pages(
                    self.service.list_prompts,
                    self.selection("project"),
                    guard=generation,
                )
            else:
                rows, metadata = await self.pages(
                    self.service.get_prompt_lineage,
                    self.selection("candidate"),
                    guard=generation,
                )
        except Exception:
            if self.active(generation):
                self.feedback(
                    "Studio could not load these versions. Check server access and lineage support."
                    if picker == "baseline"
                    else "Studio could not load the picker. Check the server connection and access."
                )
            return
        if not self.active(generation):
            return
        select = self.query_one_optional(f"#{picker}", Select)
        if select is None:
            return
        if picker == "project":
            select.set_options([(f"{r['name']} · #{r['id']}", r["id"]) for r in rows])
            if not rows:
                self.feedback("No accessible Studio projects.")
            return
        if picker == "candidate":
            select.set_options([(Text(self.version_label(r)), r["id"]) for r in rows])
            if not rows:
                self.feedback("This project has no saved prompt versions.")
            return
        candidate = self.selection("candidate")
        self.versions = {r["id"]: r for r in rows}
        self.supports_save = metadata.get("reviewed_case_capture_v1") is True
        self.query("#family-cases").set(disabled=not self.supports_save)
        options = [
            (Text(self.version_label(r)), r["id"]) for r in rows if r["id"] != candidate
        ]
        select.set_options(options)
        parent = self.versions.get(candidate, {}).get("parent_version_id")
        if parent is not None and parent != candidate and parent in self.versions:
            select.value = parent
        if not options:
            self.feedback(
                "No second live version. Choose another candidate to compare."
            )
        elif not self.supports_save:
            self.feedback(
                "This server supports comparison only. Reviewed case saving is unavailable."
            )

    def clear_run(self) -> None:
        self.generation += 1
        self.requests.clear()
        self.answers.clear()
        for side in ("baseline", "candidate"):
            self.query_one(f"#{side}-output", Static).update("")
            self.query_one(f"#retry-{side}", Button).disabled = True
            self.query_one(f"#save-{side}", Button).disabled = True

    @on(Select.Changed)
    def version_selected(self, event: Select.Changed) -> None:
        picker = event.select.id
        if event.value != event.select.value or picker not in {
            "project",
            "candidate",
            "baseline",
        }:
            return
        if not self.active():
            return
        selected = self.selection(picker)
        if self.picked.get(picker) == selected:
            return
        if selected is None:
            self.picked.pop(picker, None)
        else:
            self.picked[picker] = selected
        self.clear_run()
        self.query_one("#compare-examples", Button).disabled = not (
            picker == "baseline"
            and selected in self.versions
            and self.selection("candidate") in self.versions
        )
        if picker == "baseline":
            self.query_one("#compare", Button).disabled = (
                self.selection("baseline") is None
            )
            return
        self.feedback("")
        self.supports_save = False
        self.versions.clear()
        self.query_one("#family-cases", Button).disabled = True
        self.query_one("#compare", Button).disabled = True
        self.picked.pop("baseline", None)
        self.query_one("#baseline", Select).set_options([])
        if picker == "project":
            self.picked.pop("candidate", None)
            self.query_one("#candidate", Select).set_options([])
        self.query_one("#score", Button).disabled = self.selection("candidate") is None
        if selected is not None:
            self.run_worker(
                self.load_picker("candidate" if picker == "project" else "baseline")
            )

    def target(self) -> dict[str, str] | None:
        values = self.current_target()
        if not all(values.values()):
            self.feedback("Enter both a provider and a model.")
            return None
        return values

    @on(Button.Pressed, "#compare")
    def compare(self) -> None:
        if not self.active():
            return
        try:
            inputs = self.read_json("variables")
        except ValueError:
            self.feedback("Enter template variables as a JSON object.")
            return
        target = self.target()
        if target is None or not all(
            self.selection(side) for side in ("baseline", "candidate")
        ):
            return
        self.clear_run()
        for side in ("baseline", "candidate"):
            self.requests[side] = {
                "prompt_id": self.selection(side),
                "inputs": inputs,
                **target,
            }
            self.start_side(side)

    def start_side(self, side: str) -> None:
        request = self.requests[side]
        label = self.version_label(self.versions[request["prompt_id"]])
        self.query_one(f"#{side}-output", Static).update(f"{label}\nRunning…")
        self.query_one(f"#retry-{side}", Button).disabled = True
        self.run_worker(self.execute_side(side, label, request, self.generation))

    async def execute_side(
        self, side: str, label: str, request: dict, generation: int
    ) -> None:
        if not self.active(generation):
            return
        try:
            response = await self.service.execute_prompt(request)
            answer = response["output"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Empty response")
        except Exception:
            if self.active(generation):
                self.update_text(
                    f"#{side}-output",
                    f"{label}\nNo answer available. Retry this version.",
                )
                self.query(f"#retry-{side}").set(disabled=False)
            return
        if self.active(generation):
            self.answers[side] = answer
            self.update_text(f"#{side}-output", f"{label}\n{answer}")
            self.query(f"#save-{side}").set(disabled=not self.supports_save)

    @on(Button.Pressed, "#retry-baseline")
    @on(Button.Pressed, "#retry-candidate")
    def retry_side(self, event: Button.Pressed) -> None:
        if self.active():
            self.start_side(event.button.id.removeprefix("retry-"))

    @on(Button.Pressed, "#save-baseline")
    @on(Button.Pressed, "#save-candidate")
    def open_draft(self, event: Button.Pressed) -> None:
        side = event.button.id.removeprefix("save-")
        if self.active() and self.supports_save and side in self.answers:
            draft = ReviewCaseDraft(
                self.service,
                self.account,
                self.selection("project"),
                self.requests[side],
                self.answers[side],
            )
            self.app.push_screen(draft, self.case_saved)

    def case_saved(self, case_id: int | None) -> None:
        if case_id and self.active():
            self.feedback(f"Saved regression case #{case_id}.")

    @on(Button.Pressed, "#family-cases")
    def family_cases(self) -> None:
        from .studio_case_views import FamilyCaseDialog

        if self.active() and self.supports_save:
            self.app.push_screen(
                FamilyCaseDialog(
                    self.service,
                    self.account,
                    self.selection("project"),
                    self.selection("candidate"),
                    **self.current_target(),
                )
            )

    def current_target(self) -> dict[str, str]:
        return {
            key: self.query_one(f"#{key}", Input).value.strip()
            for key in ("provider", "model")
        }

    @on(Button.Pressed, "#score")
    @on(Button.Pressed, "#compare-examples")
    def score_cases(self, event: Button.Pressed) -> None:
        from .studio_scoring_modal import StudioScoringDialog

        compare = event.button.id == "compare-examples"
        project = self.selection("project")
        candidate = self.selection("candidate")
        baseline = self.selection("baseline") if compare else candidate
        if not self.active() or not project or not candidate or not baseline:
            return
        dialog = StudioScoringDialog(
            self.service,
            self.account,
            project,
            baseline,
            rewrite_prompt_id=candidate if compare else None,
            **self.current_target(),
        )

        def choose(chosen: int | None) -> None:
            if (
                chosen
                and dialog.chosen_original
                and self.active()
                and self.selection("project") == project
            ):
                self.clear_run()
                self.run_worker(
                    self.restore_choice(
                        project, dialog.chosen_original, chosen, self.generation
                    ),
                    group="studio-choice",
                    exclusive=True,
                )

        self.app.push_screen(dialog, choose)

    async def restore_choice(
        self, project: int, original: int, chosen: int, generation: int
    ) -> None:
        """Replace both picker lists only after checking the saved family again."""
        try:
            rows, _ = await self.pages(
                self.service.list_prompts, project, guard=generation
            )
            if not self.active(generation):
                return
            family, metadata = await self.pages(
                self.service.get_prompt_lineage, chosen, guard=generation
            )
        except Exception:
            if self.active(generation):
                self.feedback("Could not verify the saved version. Reopen the report.")
            return
        if not self.active(generation) or project != self.selection("project"):
            return
        versions = {row["id"]: row for row in family}
        if chosen not in versions or original not in versions:
            self.feedback("A saved version is no longer available. Refresh the report.")
            return
        # Some project lists contain only the head of each named history.
        prompts = {row["id"]: row for row in rows}
        prompts[chosen] = versions[chosen]
        self.versions = versions
        candidate = self.query_one("#candidate", Select)
        baseline = self.query_one("#baseline", Select)
        with self.prevent(Select.Changed):
            candidate.set_options(
                [(Text(self.version_label(r)), r["id"]) for r in prompts.values()]
            )
            candidate.value = chosen
            baseline.set_options(
                [
                    (Text(self.version_label(r)), r["id"])
                    for r in family
                    if r["id"] != chosen
                ]
            )
            if original != chosen:
                baseline.value = original
        self.picked = {"project": project, "candidate": chosen}
        if original != chosen:
            self.picked["baseline"] = original
        self.supports_save = metadata.get("reviewed_case_capture_v1") is True
        self.query_one("#family-cases", Button).disabled = not self.supports_save
        self.query_one("#score", Button).disabled = False
        self.query_one("#compare", Button).disabled = original == chosen
        self.query_one("#compare-examples", Button).disabled = original == chosen
        self.feedback(
            "Choose another version to compare with the original."
            if original == chosen
            else f"Selected saved version #{chosen} for comparison."
        )
        candidate.focus()


class ReviewCaseDraft(StudioDialog):
    def __init__(
        self, service, account, project_id: int, request: dict, answer: str
    ) -> None:
        super().__init__(service, account)
        self.project_id = project_id
        self.request = request
        self.answer = answer
        self.confirmed_json = None
        self.capture_uuid = None

    def compose(self) -> ComposeResult:
        original = json.dumps(self.request["inputs"], ensure_ascii=False, indent=2)
        with VerticalScroll():
            yield Label("Review regression case")
            yield Static(
                f"Version #{self.request['prompt_id']} · {self.request['provider']} / {self.request['model']}",
                markup=False,
            )
            yield Label("Original run input")
            yield Static(original, markup=False)
            yield Label("Observed answer")
            yield Static(self.answer, markup=False, classes="library-studio-answer")
            yield Label("Test input (editable)")
            yield TextArea(original, id="case-input")
            yield Label("Reviewer note")
            yield TextArea(id="note")
            yield Select(
                [
                    ("Expected answer", "exact_response"),
                    ("Human review", "human_review"),
                ],
                value="exact_response",
                allow_blank=False,
                id="grading",
            )
            yield Label("Expected answer")
            yield TextArea(id="expected")
            yield Button("Confirm save", id="confirm-case")
            yield Button("Cancel", id="cancel-draft")
            yield Static("", id="feedback", markup=False)

    @on(Select.Changed, "#grading")
    def grading_changed(self, event: Select.Changed) -> None:
        self.query_one("#expected", TextArea).disabled = event.value == "human_review"

    @on(Button.Pressed, "#cancel-draft")
    def cancel_draft(self) -> None:
        self.dismiss()

    @on(Button.Pressed, "#confirm-case")
    async def confirm(self) -> None:
        if not self.active():
            return
        try:
            inputs = self.read_json("case-input")
        except ValueError:
            self.feedback("Enter the test input as a JSON object.")
            return
        mode = self.query_one("#grading", Select).value
        expected = self.query_one("#expected", TextArea).text
        if mode == "exact_response" and not expected.strip():
            self.feedback("Enter the expected answer or choose Human review.")
            return
        payload = {
            "project_id": self.project_id,
            "inputs": inputs,
            "description": self.query_one("#note", TextArea).text,
            "review_capture": {
                "source_prompt_id": self.request["prompt_id"],
                "run_inputs": self.request["inputs"],
                "observed_output": self.answer,
                "model": self.request["model"],
                "provider": self.request["provider"],
                "grading_mode": mode,
            },
        }
        if mode == "exact_response":
            payload["expected_outputs"] = {"response": expected}
        # JSON distinguishes true from 1 even though equal Python dictionaries do not.
        confirmed_json = json.dumps(payload, sort_keys=True, allow_nan=False)
        if confirmed_json != self.confirmed_json:
            self.capture_uuid = str(uuid4())
            self.confirmed_json = confirmed_json
        capture = {**payload["review_capture"], "capture_uuid": self.capture_uuid}
        button = self.query_one("#confirm-case", Button)
        button.disabled = True
        try:
            saved = await self.service.create_test_case(
                {**payload, "review_capture": capture}
            )
            case_id = saved["id"]
        except Exception:
            if self.active():
                self.feedback(
                    "Save could not be confirmed. Retry to recover the case ID."
                )
                button.disabled = False
            return
        if self.active():
            self.dismiss(case_id)


def open_prompt_studio_modal(screen: Any, app: Any) -> None:
    """Open ``StudioCompareModal`` for the active server context, or notify."""
    try:
        owner = screen.app_instance
    except AttributeError:
        owner = None
    if owner is None:
        owner = app
    try:
        service = owner.prompt_studio_scope_service
    except AttributeError:
        service = None
    try:
        provider = owner.server_context_provider
    except AttributeError:
        provider = None
    if service is None or provider is None:
        app.notify("Connect to a server to open Prompt Studio.")
        return
    try:
        dialog = StudioCompareModal(service, provider.build_client)
    except Exception:
        app.notify("Connect to an authenticated server to open Prompt Studio.")
        return
    app.push_screen(dialog)
