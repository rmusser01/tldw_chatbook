"""Shared, presentation-only Prompt-variable collection dialog."""

from __future__ import annotations

from dataclasses import dataclass, field

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches, QueryError
from textual.events import DescendantFocus
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Static

from tldw_chatbook.Prompt_Management.prompt_variables import (
    PromptApplicationDestination,
    PromptVariableApplication,
    PromptVariablePlan,
    compile_prompt_variables,
    validate_prompt_application_guards,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.glyph_fallback import ascii_glyph_mode
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


MODAL_ID = "prompt-variables-dialog"
DESTINATION_COPY_ID = "prompt-variables-destination"
SYSTEM_CHECKBOX_ID = "prompt-variables-apply-system"
SYSTEM_STATE_ID = "prompt-variables-system-state"
SYSTEM_COPY_ID = "prompt-variables-system-copy"
VARIABLES_SCROLL_ID = "prompt-variables-scroll"
STATUS_ID = "prompt-variables-status"
APPLY_BUTTON_ID = "prompt-variables-apply"
ORIGINAL_BUTTON_ID = "prompt-variables-original"
CANCEL_BUTTON_ID = "prompt-variables-cancel"
VARIABLE_ROW_CLASS = "prompt-variable-row"
VARIABLE_INPUT_CLASS = "prompt-variable-input"

SYSTEM_CHECKBOX_COPY = (
    "Replace the current session System prompt with this System template"
)


class GlyphCheckbox(Checkbox):
    """A checkbox whose state is a glyph rather than a colour (task-32074).

    Textual paints the toggle's inner ``X`` in the button's own background
    while the value is ``False``, so an unchecked box reads as an empty frame
    -- state by colour alone, and indistinguishable from a checked one in a
    plain-text capture (critique #8 met exactly that here). Rendering the
    state as ``☑``/``☐`` (``[x]``/``[ ]`` under ASCII glyphs) keeps the
    widget, its id and its ``Changed`` messages untouched.
    """

    def render(self) -> Content:
        """Paint only the glyph; the full label lives beside this narrow control."""
        return self._button

    @property
    def _button(self) -> Content:
        """Return the state glyph in place of Textual's colour-only button."""
        checked, unchecked = (
            ("[x]", "[ ]") if ascii_glyph_mode() else ("☑", "☐")
        )
        return Content(checked if self.value else unchecked)


@dataclass(frozen=True, slots=True)
class PromptVariablesDialogRequest:
    """Ephemeral source lanes and guards captured before opening the dialog."""

    system_text: str | None = field(repr=False)
    user_text: str | None = field(repr=False)
    destination: PromptApplicationDestination
    target_session_id: str
    composer_fingerprint: str | None = field(repr=False)
    system_fingerprint: str | None = field(repr=False)

    def __post_init__(self) -> None:
        if self.system_text is None and self.user_text is None:
            raise ValueError("Prompt variable dialog requires at least one source lane")
        if self.system_text is not None and not isinstance(self.system_text, str):
            raise TypeError("Prompt variable dialog System source must be text")
        if self.user_text is not None and not isinstance(self.user_text, str):
            raise TypeError("Prompt variable dialog User source must be text")
        validate_prompt_application_guards(
            destination=self.destination,
            target_session_id=self.target_session_id,
            composer_fingerprint=self.composer_fingerprint,
            system_fingerprint=self.system_fingerprint,
            requires_system_fingerprint=self.system_text is not None,
        )


class PromptVariablesDialog(
    SafeModalDismissMixin, ModalScreen[PromptVariableApplication | None]
):
    """Collect shared values and return a guarded application without mutation."""

    SAFE_MODAL_CONTENT = "#prompt-variables-dialog"
    BINDINGS = [Binding("escape", "request_safe_cancel", "Cancel", show=False)]

    def __init__(self, request: PromptVariablesDialogRequest) -> None:
        super().__init__()
        self.request = request
        self._system_selected = False
        self._values: dict[str, str] = {}
        self._plan = self._compile_active_plan()
        self._last_focused_variable: str | None = None
        self._close_prompt = False

    def compose(self) -> ComposeResult:
        with Vertical(id=MODAL_ID):
            yield Static(
                "Prompt variables", classes="console-modal-header", markup=False
            )
            yield Static(
                self._destination_copy,
                id=DESTINATION_COPY_ID,
                markup=False,
            )
            if self.request.system_text is not None:
                with Horizontal(id="prompt-variables-system-authorization"):
                    yield GlyphCheckbox(
                        SYSTEM_CHECKBOX_COPY,
                        value=False,
                        id=SYSTEM_CHECKBOX_ID,
                    )
                    yield Static("Off", id=SYSTEM_STATE_ID, markup=False)
                    yield Static(
                        SYSTEM_CHECKBOX_COPY,
                        id=SYSTEM_COPY_ID,
                        markup=False,
                    )
            with VerticalScroll(id=VARIABLES_SCROLL_ID, can_focus=False):
                yield from self._variable_rows()
            yield Static(self._status_copy, id=STATUS_ID, markup=False)
            with Horizontal(id="prompt-variables-actions"):
                yield Button("Cancel", id=CANCEL_BUTTON_ID)
                yield Button(
                    "Use original placeholders",
                    id=ORIGINAL_BUTTON_ID,
                    disabled=not self._can_use_original,
                )
                yield Button(
                    "Apply",
                    id=APPLY_BUTTON_ID,
                    variant="primary",
                    disabled=not self._can_apply,
                )

    def on_mount(self) -> None:
        """Focus the first variable input, or the first actionable control."""
        inputs = [
            widget
            for widget in self.query(f".{VARIABLE_INPUT_CLASS}")
            if isinstance(widget, Input)
        ]
        if inputs:
            inputs[0].focus()
            return
        checkboxes = list(self.query(f"#{SYSTEM_CHECKBOX_ID}"))
        if checkboxes:
            checkboxes[0].focus()
            return
        apply_buttons = list(self.query(f"#{APPLY_BUTTON_ID}"))
        if apply_buttons and not getattr(apply_buttons[0], "disabled", True):
            apply_buttons[0].focus()

    @property
    def _destination_copy(self) -> str:
        if self.request.destination == "replace_snapshot":
            return "Replace the current Console draft"
        return "Append to the current Console draft"

    @property
    def _has_active_lane(self) -> bool:
        return self._system_selected or self.request.user_text is not None

    @property
    def _can_apply(self) -> bool:
        return self._has_active_lane and self._plan.is_valid

    @property
    def _can_use_original(self) -> bool:
        return self._has_active_lane

    @property
    def _status_copy(self) -> str:
        if not self._has_active_lane:
            return "Select a prompt slot to apply"
        if not self._plan.is_valid:
            if self._plan.issues[0].code == "name_too_long":
                return "A Prompt variable name exceeds 64 characters."
            return "This Prompt has more than 64 variables."
        return ""

    def _compile_active_plan(self) -> PromptVariablePlan:
        return compile_prompt_variables(
            system_text=(self.request.system_text if self._system_selected else None),
            user_text=self.request.user_text,
        )

    def _variable_rows(self) -> list[Vertical]:
        rows: list[Vertical] = []
        for index, variable in enumerate(self._plan.variables):
            lane_copy = " + ".join(lane.title() for lane in variable.lanes)
            rows.append(
                Vertical(
                    Static(
                        f"{variable.name} — {lane_copy}",
                        classes="prompt-variable-label",
                        markup=False,
                    ),
                    Input(
                        value=self._values.get(variable.name, ""),
                        id=f"prompt-variable-value-{index}",
                        classes=VARIABLE_INPUT_CLASS,
                    ),
                    classes=VARIABLE_ROW_CLASS,
                )
            )
        return rows

    def _capture_visible_values(self) -> None:
        inputs = list(self.query(f".{VARIABLE_INPUT_CLASS}"))
        for variable, widget in zip(self._plan.variables, inputs, strict=True):
            if isinstance(widget, Input):
                self._values[variable.name] = widget.value

    def _focused_variable_name(self) -> str | None:
        focused = self.focused
        if not isinstance(focused, Input):
            return self._last_focused_variable
        for variable, widget in zip(
            self._plan.variables,
            self.query(f".{VARIABLE_INPUT_CLASS}"),
            strict=True,
        ):
            if widget is focused:
                return variable.name
        return self._last_focused_variable

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        widget = event.widget
        if not isinstance(widget, Input) or not widget.has_class(VARIABLE_INPUT_CLASS):
            return
        for variable, value_input in zip(
            self._plan.variables,
            self.query(f".{VARIABLE_INPUT_CLASS}"),
            strict=True,
        ):
            if value_input is widget:
                self._last_focused_variable = variable.name
                return

    def _restore_variable_focus(self, variable_name: str | None) -> None:
        if variable_name is None:
            return
        for variable, widget in zip(
            self._plan.variables,
            self.query(f".{VARIABLE_INPUT_CLASS}"),
            strict=True,
        ):
            if variable.name == variable_name and isinstance(widget, Input):
                widget.focus()
                return

    def _sync_action_state(self) -> None:
        self.query_one(f"#{APPLY_BUTTON_ID}", Button).disabled = not self._can_apply
        self.query_one(
            f"#{ORIGINAL_BUTTON_ID}", Button
        ).disabled = not self._can_use_original
        self.query_one(f"#{STATUS_ID}", Static).update(self._status_copy)

    def _application(self, *, render: bool) -> PromptVariableApplication:
        self._capture_visible_values()
        apply_system = self._system_selected
        apply_user = self.request.user_text is not None
        if render:
            lanes = self._plan.render(self._values)
            system_text = lanes.system_text
            user_text = lanes.user_text
        else:
            system_text = self.request.system_text if apply_system else None
            user_text = self.request.user_text if apply_user else None
        return PromptVariableApplication(
            system_text=system_text,
            user_text=user_text,
            apply_system=apply_system,
            apply_user=apply_user,
            destination=self.request.destination,
            target_session_id=self.request.target_session_id,
            composer_fingerprint=self.request.composer_fingerprint,
            system_fingerprint=(
                self.request.system_fingerprint if apply_system else None
            ),
        )

    def _has_unsaved_edits(self) -> bool:
        values = dict(self._values)
        try:
            inputs = list(self.query(f".{VARIABLE_INPUT_CLASS}"))
            for variable, widget in zip(self._plan.variables, inputs, strict=True):
                if isinstance(widget, Input):
                    values[variable.name] = widget.value
        except (NoMatches, QueryError, ValueError):
            pass
        return any(values.values())

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        if self._close_prompt:
            return
        if not self._has_unsaved_edits():
            self.dismiss_safe_once(None)
            return
        self._close_prompt = True

        def confirmed(choice: bool | None) -> None:
            self._close_prompt = False
            if choice and self.is_mounted:
                self.call_after_refresh(self.dismiss_safe_once_when_on_top, None)

        self.app.push_screen(
            ConfirmationDialog(
                title="Discard unsaved edits?",
                message=(
                    "Your prompt variable values will be lost if you close "
                    "without applying."
                ),
                confirm_label="Discard edits",
                cancel_label="Keep editing",
            ),
            confirmed,
        )

    async def confirm_quit(self) -> bool:
        """Honor the same unsaved-edits guard during the app's quit walk."""
        if not self._has_unsaved_edits():
            return True
        from tldw_chatbook.Widgets.confirmation_dialog import (
            confirm_quit_discarding_edits,
        )

        return await confirm_quit_discarding_edits(
            self, "Quitting discards your unsaved prompt variable values."
        )

    @on(Input.Submitted, f".{VARIABLE_INPUT_CLASS}")
    def _variable_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        inputs = [
            widget
            for widget in self.query(f".{VARIABLE_INPUT_CLASS}")
            if isinstance(widget, Input)
        ]
        try:
            index = inputs.index(event.input)
        except ValueError:
            return
        if index + 1 < len(inputs):
            inputs[index + 1].focus()
            return
        if self._can_apply:
            self.dismiss(self._application(render=True))

    @on(Button.Pressed, f"#{CANCEL_BUTTON_ID}")
    async def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    @on(Button.Pressed, f"#{APPLY_BUTTON_ID}")
    def _apply(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(self._application(render=True))

    @on(Button.Pressed, f"#{ORIGINAL_BUTTON_ID}")
    def _use_original(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(self._application(render=False))

    @on(Checkbox.Changed, f"#{SYSTEM_CHECKBOX_ID}")
    async def _system_selection_changed(self, event: Checkbox.Changed) -> None:
        focus_name = self._focused_variable_name()
        self._capture_visible_values()
        self._system_selected = event.value
        self.query_one(f"#{SYSTEM_STATE_ID}", Static).update(
            "On" if event.value else "Off"
        )
        self._plan = self._compile_active_plan()
        scroll = self.query_one(f"#{VARIABLES_SCROLL_ID}", VerticalScroll)
        await scroll.remove_children()
        await scroll.mount_all(self._variable_rows())
        self._sync_action_state()
        self._restore_variable_focus(focus_name)
        self.call_after_refresh(self._restore_variable_focus, focus_name)
