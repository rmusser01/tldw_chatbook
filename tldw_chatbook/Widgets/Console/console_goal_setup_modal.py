"""Private immutable goal setup; provisioning and authority belong to the service."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from uuid import uuid4

from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    Input,
    Label,
    Select,
    SelectionList,
    Static,
    TextArea,
)

from tldw_chatbook.Agents.goal_models import GoalRequest, GoalSnapshot
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

_DEFAULT_OBJECTIVE_SENTINEL = "Describe the result you want"
_DEFAULT_CRITERIA_SENTINEL = "Describe how the result will be checked"


class ConsoleGoalSetupModal(SafeModalDismissMixin, ModalScreen[GoalSnapshot | None]):
    """Edit the purpose of an already resolved authority selection."""

    SAFE_MODAL_CONTENT = ".goal-dialog-panel"
    BINDINGS = (("escape", "request_safe_cancel", "Cancel"),)

    def __init__(
        self,
        request: GoalRequest,
        *,
        start: Callable[[GoalRequest, str], Awaitable[GoalSnapshot]],
        bindings=(),
        tool_ids=(),
        discover_tools=None,
        configure=None,
    ) -> None:
        super().__init__()
        self.request, self._start = request, start
        self.bindings, self.tool_ids, self.configure = bindings, tool_ids, configure
        self.launch_id = uuid4().hex
        self._submitted: GoalRequest | None = None
        self._busy = False
        self.discover_tools = discover_tools
        self._binding_version = 0
        self._catalog_binding_id = request.binding.binding_id
        self._refreshing_tools = False
        self._launch_result: GoalSnapshot | None = None

    def compose(self) -> ComposeResult:
        p = self.request.policy
        with Vertical(classes="goal-dialog-panel"):
            with VerticalScroll(classes="goal-dialog-scroll"):
                yield Label("Start a goal", classes="goal-dialog-text")
                yield Static(
                    f"{self.request.provider.provider} / {self.request.provider.model}",
                    markup=False,
                    classes="goal-dialog-text",
                )
                yield Label("Objective", classes="goal-dialog-text")
                initial_objective = (
                    ""
                    if self.request.objective == _DEFAULT_OBJECTIVE_SENTINEL
                    else self.request.objective
                )
                yield TextArea(
                    initial_objective,
                    placeholder=_DEFAULT_OBJECTIVE_SENTINEL,
                    id="goal-objective",
                    classes="goal-dialog-editor",
                )
                yield Label("Success criteria", classes="goal-dialog-text")
                initial_criteria = (
                    ""
                    if self.request.criteria == _DEFAULT_CRITERIA_SENTINEL
                    else self.request.criteria
                )
                yield TextArea(
                    initial_criteria,
                    placeholder=_DEFAULT_CRITERIA_SENTINEL,
                    id="goal-criteria",
                    classes="goal-dialog-editor",
                )
                if self.bindings:
                    yield Label("Project binding", classes="goal-dialog-text")
                    yield Select(
                        [
                            (b.locator + " (" + b.access + ")", b.binding_id)
                            for b in self.bindings
                        ],
                        value=self.request.binding.binding_id,
                        allow_blank=False,
                        id="goal-binding",
                    )
                    if any(b.access == "ro" for b in self.bindings):
                        yield Label(
                            "Additional read-only sources (optional)",
                            classes="goal-dialog-text",
                        )
                        yield SelectionList(
                            *[
                                (b.locator, b.binding_id, False)
                                for b in self.bindings
                                if b.access == "ro"
                            ],
                            id="goal-sources",
                            classes="goal-dialog-selections",
                        )
                    yield Label(
                        "Tools (selection narrows existing permissions)",
                        classes="goal-dialog-text",
                    )
                    yield SelectionList(
                        *[
                            (t, t, t in self.request.tool_scope.catalog_tools)
                            for t in self.tool_ids
                        ],
                        id="goal-tools",
                        classes="goal-dialog-selections",
                    )
                    with Collapsible(
                        title="Optional: trusted validation skill",
                        collapsed=True,
                        id="goal-validation-section",
                    ):
                        yield Label(
                            "Trusted validation skill (optional)",
                            classes="goal-dialog-text",
                        )
                        yield Input(placeholder="Skill name", id="goal-skill")
                        yield Label(
                            "Script path within the trusted skill",
                            classes="goal-dialog-text",
                        )
                        yield Input(placeholder="scripts/check.py", id="goal-script")
                        yield Label(
                            "Arguments (JSON array; include the project path explicitly)",
                            classes="goal-dialog-text",
                        )
                        yield Input(
                            "",
                            placeholder='Optional JSON array, e.g. ["/path/to/project"]',
                            id="goal-arguments",
                        )
                        yield Label(
                            "Checked input paths (JSON array, relative to the project)",
                            classes="goal-dialog-text",
                        )
                        yield Input(
                            "",
                            placeholder='JSON array of relative paths, e.g. ["file.txt"]',
                            id="goal-inputs",
                        )
                yield Static(
                    "Selected tools: "
                    + ", ".join(
                        self.request.tool_scope.catalog_tools
                        + self.request.tool_scope.runtime_tools
                    ),
                    id="goal-selected-tools",
                    markup=False,
                    classes="goal-dialog-text",
                )
                yield Static(
                    "Selected checks: "
                    + (
                        "; ".join(
                            f"{v.id}: {v.verifier_path} {list(v.arguments)}; inputs {list(v.input_paths)}"
                            for v in self.request.verifiers
                        )
                        or "None — result review cannot supply missing objective proof."
                    ),
                    id="goal-selected-checks",
                    markup=False,
                    classes="goal-dialog-text",
                )
                yield Static(
                    f"{p.iterations} iterations; {p.model_calls} model calls; {p.budget_tokens:,} budget tokens; {p.output_tokens:,} output tokens/call; {p.wall_seconds}s elapsed. Each iteration: {p.iteration_model_turns} turns, {p.iteration_steps} steps, {p.iteration_wall_seconds}s. Waits and pauses count after acceptance. Unknown usage stays reserved. Raising settings does not refill this goal.",
                    markup=False,
                    classes="goal-dialog-text",
                )
                yield Static(
                    "File writes, glob and grep stay within the selected project. Selected read-only sources support fs_read/fs_list under existing permissions. Trusted CLI scripts run with the configured executor’s actual authority; the scratch directory is not an OS sandbox. Existing trust and approval rules still apply.",
                    markup=False,
                    classes="goal-dialog-text",
                )
                yield Checkbox(
                    "Require human result review",
                    value=self.request.human_review_required,
                    id="goal-human-review",
                )
                yield Static(
                    "", id="goal-setup-error", markup=False, classes="goal-dialog-text"
                )
            with Horizontal(classes="goal-dialog-actions"):
                yield Button("Cancel", id="goal-cancel", classes="goal-dialog-action")
                if self.configure:
                    back_button = Button(
                        "Back to edit",
                        id="goal-back-to-edit",
                        classes="goal-dialog-action",
                    )
                    back_button.display = False
                    yield back_button
                yield Button(
                    "Review launch" if self.configure else "Start",
                    id="goal-start",
                    variant="primary",
                    classes="goal-dialog-action",
                )

    @on(Select.Changed, "#goal-binding")
    def binding_selected(self) -> None:
        if (
            self.discover_tools is None
            or self._submitted is not None
            or not self.query("#goal-start")
        ):
            return
        binding_id = self.query_one("#goal-binding", Select).value
        self._binding_version += 1
        self._refreshing_tools = True
        self.query_one("#goal-start", Button).disabled = True
        choices = self.query_one("#goal-tools", SelectionList)
        choices.disabled = True
        self.refresh_tools(binding_id, self._binding_version, tuple(choices.selected))

    @work(exclusive=True, group="goal-tools")
    async def refresh_tools(
        self, binding_id, version: int, selected: tuple[str, ...]
    ) -> None:
        try:
            binding = next(b for b in self.bindings if b.binding_id == binding_id)
            tools = await self.discover_tools(binding)
            if (
                not self.is_current
                or not self.query("#goal-start")
                or not self.query("#goal-tools")
                or not self.query("#goal-setup-error")
                or version != self._binding_version
            ):
                return
            choices = self.query("#goal-tools").first(SelectionList)
            error = self.query("#goal-setup-error").first(Static)
            choices.clear_options()
            choices.add_options([(tool, tool, tool in selected) for tool in tools])
            self.tool_ids = tools
            self._catalog_binding_id = binding_id
            error.update("")
        except Exception as exc:  # noqa: BLE001 - fail closed on changed discovery
            if (
                self.is_current
                and self.query("#goal-start")
                and self.query("#goal-tools")
                and self.query("#goal-setup-error")
                and version == self._binding_version
            ):
                self._catalog_binding_id = None
                self.query("#goal-tools").first(SelectionList).clear_options()
                self.tool_ids = ()
                self.query("#goal-setup-error").first(Static).update(
                    str(exc)
                    if isinstance(exc, (ValueError, RuntimeError))
                    else "Tools could not be refreshed. Select the project again to retry."
                )
        finally:
            if (
                self.is_current
                and self.query("#goal-start")
                and self.query("#goal-tools")
                and self.query("#goal-setup-error")
                and version == self._binding_version
            ):
                self._refreshing_tools = False
                self._update_controls()

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        if not self._busy:
            self.dismiss_safe_once(None)

    async def confirm_quit(self) -> bool:
        """Refuse Ctrl+Q while the launch runs, as Escape does (TASK-38747).

        Returns:
            True to let the quit proceed; False to stay.
        """
        if not self._busy:
            return True
        from tldw_chatbook.Widgets.quit_while_working import (
            refuse_quit_while_working,
        )

        return await refuse_quit_while_working(self, "The goal is still being set up.")

    @on(Button.Pressed, "#goal-cancel")
    async def cancel_pressed(self) -> None:
        await self.request_safe_cancel(source="button")

    @on(Button.Pressed, "#goal-back-to-edit")
    def back_to_edit_pressed(self) -> None:
        if self._busy or self._submitted is None:
            return
        self._submitted = None
        self.launch_id = uuid4().hex
        if self.query("#goal-start"):
            self.query_one("#goal-start", Button).label = (
                "Review launch" if self.configure else "Start"
            )
        if self.query("#goal-setup-error"):
            self.query_one("#goal-setup-error", Static).update("")
        self._update_controls()
        if self.query("#goal-objective"):
            self.query_one("#goal-objective", TextArea).focus()

    @on(Button.Pressed, "#goal-start")
    def start_pressed(self) -> None:
        if not self._busy and not self._refreshing_tools:
            self._busy = True
            self._update_controls()
            self.launch()

    def _update_controls(self) -> None:
        """Lock the entire submission before validation can yield."""
        if not self.query("#goal-start"):
            return
        locked = self._busy or self._submitted is not None
        for widget in self.query("Input, TextArea, Select, SelectionList, Checkbox"):
            widget.disabled = locked
        if self.query("#goal-tools"):
            self.query_one("#goal-tools", SelectionList).disabled = (
                locked or self._refreshing_tools or self._catalog_binding_id is None
            )
        if self.query("#goal-back-to-edit"):
            back_button = self.query_one("#goal-back-to-edit", Button)
            back_button.display = self._submitted is not None
            back_button.disabled = self._busy
        self.query_one("#goal-start", Button).disabled = (
            self._busy
            or self._refreshing_tools
            or (self.discover_tools is not None and self._catalog_binding_id is None)
        )

    def _finish_launch(self) -> None:
        """Deliver a completed launch only when this exact modal is on top."""
        if (
            self._launch_result is None
            or not self.is_mounted
            or self.app.screen is not self
        ):
            return
        result, self._launch_result = self._launch_result, None
        self.dismiss_safe_once(result)

    def on_screen_resume(self) -> None:
        self.call_after_refresh(self._finish_launch)

    def on_unmount(self) -> None:
        self._launch_result = None

    @work(exclusive=True, group="goal-launch")
    async def launch(self) -> None:
        try:
            if self._submitted is None:
                version = self._binding_version
                objective = self.query_one("#goal-objective", TextArea).text
                criteria = self.query_one("#goal-criteria", TextArea).text
                if not objective.strip() or not criteria.strip():
                    raise ValueError(
                        "Enter both an objective and success criteria before continuing."
                    )
                values = self.request.model_dump()
                values.update(
                    objective=objective,
                    criteria=criteria,
                    human_review_required=self.query_one(
                        "#goal-human-review", Checkbox
                    ).value,
                )
                if self.configure:
                    values["binding"] = next(
                        b
                        for b in self.bindings
                        if b.binding_id == self.query_one("#goal-binding", Select).value
                    ).model_dump()
                    if (
                        self.discover_tools
                        and self._catalog_binding_id != values["binding"]["binding_id"]
                    ):
                        raise ValueError(
                            "Wait for the selected project's tools to refresh."
                        )
                    source_ids = (
                        self.query_one("#goal-sources", SelectionList).selected
                        if self.query("#goal-sources")
                        else []
                    )
                    values["source_bindings"] = tuple(
                        b.model_dump()
                        for b in self.bindings
                        if b.binding_id in source_ids
                        and b.binding_id != values["binding"]["binding_id"]
                    )
                    values["tool_scope"]["catalog_tools"] = tuple(
                        self.query_one("#goal-tools", SelectionList).selected
                    )
                    skill_name = self.query_one("#goal-skill", Input).value.strip()
                    script_path = self.query_one("#goal-script", Input).value.strip()
                    raw_arguments = self.query_one(
                        "#goal-arguments", Input
                    ).value.strip()
                    raw_inputs = self.query_one("#goal-inputs", Input).value.strip()
                    if not skill_name and not script_path:
                        arguments: list[object] = []
                        inputs: list[object] = []
                    else:
                        try:
                            arguments = (
                                json.loads(raw_arguments) if raw_arguments else []
                            )
                            inputs = json.loads(raw_inputs) if raw_inputs else []
                        except json.JSONDecodeError as exc:
                            raise ValueError(
                                "Arguments and checked inputs must be valid JSON arrays."
                            ) from exc
                        if not isinstance(arguments, list) or not isinstance(
                            inputs, list
                        ):
                            raise ValueError(
                                "Arguments and checked inputs must be JSON arrays."
                            )
                    submitted = await self.configure(
                        values,
                        skill_name,
                        script_path,
                        tuple(arguments),
                        tuple(inputs),
                    )
                    if not self.is_mounted or not all(
                        self.query(f"#goal-{name}")
                        for name in (
                            "selected-tools",
                            "selected-checks",
                            "setup-error",
                            "start",
                        )
                    ):
                        return
                else:
                    submitted = GoalRequest.model_validate(values)
                if version != self._binding_version:
                    raise ValueError(
                        "Project selection changed. Review the current launch again."
                    )
                submitted.validate_verifier_invocations()
                self._submitted = submitted
                if self.configure:
                    self.query("#goal-selected-tools").first(Static).update(
                        "Selected tools: "
                        + ", ".join(
                            self._submitted.tool_scope.catalog_tools
                            + self._submitted.tool_scope.runtime_tools
                        )
                    )
                    self.query("#goal-selected-checks").first(Static).update(
                        "Selected checks: "
                        + (
                            "; ".join(
                                f"{v.id}: {v.verifier_path} {list(v.arguments)}; inputs {list(v.input_paths)}"
                                for v in self._submitted.verifiers
                            )
                            or "None"
                        )
                    )
                    for widget in self.query(
                        "Input, TextArea, Select, SelectionList, Checkbox"
                    ):
                        widget.disabled = True
                    self.query("#goal-setup-error").first(Static).update(
                        "Launch selections are fixed. Start to run, or Back to edit to change the setup."
                    )
                    self.query("#goal-start").first(Button).label = "Start"
                    self.query("#goal-selected-checks").first().scroll_visible()
                    return
            result = await self._start(self._submitted, self.launch_id)
            if self.is_mounted:
                self._launch_result = result
                self._finish_launch()
        except Exception as exc:  # noqa: BLE001 - preserve a recoverable saved launch
            if not self.is_mounted or not self.query("#goal-setup-error"):
                return
            self.query("#goal-setup-error").first(Static).update(
                str(exc)
                if isinstance(exc, (ValueError, RuntimeError))
                else "Setup could not finish. Reopen Goal runs and retry the saved setup."
            )
        finally:
            self._busy = False
            from tldw_chatbook.Widgets.quit_while_working import forget_quit_refusal

            forget_quit_refusal(self)
            if self.is_mounted:
                self._update_controls()
