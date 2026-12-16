"""Disposable two-lifetime native reasoning editor; all mutations belong to host."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Static, TextArea

from tldw_chatbook.Chat.reasoning_prefill import (
    PrefillValidationError,
    PrefillValue,
    make_prefill_value,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

Scope = Literal["next_send", "pinned"]


@dataclass(frozen=True)
class ReasoningPrefillEdit:
    """Captured section submission; authored body never appears in repr."""

    session_id: str
    expected_revision: int
    scope: Scope
    value: PrefillValue | None = field(repr=False)


@dataclass(frozen=True)
class ReasoningPrefillApplyResult:
    """Content-free host acknowledgment."""

    applied: bool
    revision: int
    reason_code: str | None = None


class ConsoleReasoningPrefillModal(SafeModalDismissMixin, ModalScreen[None]):
    """Keep each exact draft independently until explicit save or discard."""

    CSS_PATH = str(
        Path(__file__).resolve().parents[2]
        / "css"
        / "screen_modal_console_reasoning_prefill.tcss"
    )
    SAFE_MODAL_CONTENT = "#reasoning-prefill-modal"
    BINDINGS: ClassVar[list] = [("escape", "request_safe_cancel", "Close")]

    def __init__(
        self,
        *,
        session_id: str,
        revision: int,
        apply: Callable[[ReasoningPrefillEdit], Awaitable[ReasoningPrefillApplyResult]],
        next_send: PrefillValue | None = None,
        pinned: PrefillValue | None = None,
        summary: str = "",
        recovery: bool = False,
        refresh: Callable[
            ..., Awaitable[tuple[int, str, dict[Scope, PrefillValue | None]]]
        ]
        | None = None,
        change_model: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(classes="reasoning-prefill-screen")
        self.session_id = session_id
        self.expected_revision = revision
        self._apply = apply
        self._refresh = refresh
        self._change_model = change_model
        self._summary = summary
        self._recovery = recovery
        self._baselines = {
            scope: (value.text, value.enabled) if value else ("", True)
            for scope, value in [("next_send", next_send), ("pinned", pinned)]
        }
        self._pending = False

    def compose(self) -> ComposeResult:
        with Vertical(id="reasoning-prefill-modal"):
            yield Static(
                "Reasoning prefill",
                classes="console-modal-header reasoning-prefill-label",
                markup=False,
            )
            with VerticalScroll(id="reasoning-sections"):
                yield Static(
                    self._summary,
                    id="reasoning-summary",
                    classes="reasoning-prefill-label",
                    markup=False,
                )
                for scope, label in [
                    ("next_send", "Next send"),
                    ("pinned", "Pinned to this chat"),
                ]:
                    text, enabled = self._baselines[scope]
                    with Vertical(classes="reasoning-section"):
                        yield Static(
                            label,
                            classes="form-section-title reasoning-prefill-label",
                            markup=False,
                        )
                        yield Checkbox(
                            "Enabled", value=enabled, id=f"reasoning-{scope}-enabled"
                        )
                        yield TextArea(
                            text,
                            id=f"reasoning-{scope}-text",
                            classes="reasoning-prefill-text",
                        )
                        with Horizontal(classes="reasoning-actions"):
                            yield Button(
                                "Save",
                                id=f"reasoning-{scope}-save",
                                classes="reasoning-prefill-action",
                                disabled=scope == "pinned" and self._recovery,
                            )
                            yield Button(
                                "Clear",
                                id=f"reasoning-{scope}-clear",
                                classes="reasoning-prefill-action",
                                disabled=scope == "pinned" and self._recovery,
                            )
                            if scope == "pinned":
                                reset = Button(
                                    "Reset unreadable pin",
                                    id="reasoning-pinned-reset",
                                    classes="reasoning-prefill-action",
                                )
                                reset.display = self._recovery
                                yield reset
                yield Static(
                    "Clearing or disabling Next send exposes an enabled pin. Disable retains your text. Accepted turns keep their captured input.",
                    classes="reasoning-prefill-label",
                    markup=False,
                )
            yield Static(
                "",
                id="reasoning-status",
                classes="reasoning-prefill-label",
                markup=False,
            )
            with Horizontal(classes="reasoning-actions"):
                yield Button(
                    "Refresh / review",
                    id="reasoning-refresh",
                    classes="reasoning-prefill-action",
                    disabled=self._refresh is None,
                )
                if self._change_model:
                    yield Button(
                        "Change model",
                        id="reasoning-model",
                        classes="reasoning-prefill-action",
                    )
                yield Button(
                    "Close", id="reasoning-close", classes="reasoning-prefill-action"
                )
                discard = Button(
                    "Discard changes",
                    id="reasoning-discard",
                    classes="reasoning-prefill-action",
                )
                discard.display = False
                yield discard

    def on_mount(self) -> None:
        for editor in self.query("#reasoning-next_send-text").results(TextArea):
            editor.focus(scroll_visible=False)

    def _draft(self, scope: Scope) -> tuple[str, bool]:
        return (
            self.query_one(f"#reasoning-{scope}-text", TextArea).text,
            self.query_one(f"#reasoning-{scope}-enabled", Checkbox).value,
        )

    def section_dirty(self, scope: Scope) -> bool:
        """Whether this section differs from its last acknowledged submission."""
        return self._draft(scope) != self._baselines[scope]

    def _has_unsaved_edits(self) -> bool:
        return self.section_dirty("next_send") or self.section_dirty("pinned")

    async def confirm_quit(self) -> bool:
        """Protect an in-flight save and both drafts during the app's quit walk."""
        if self._pending:
            from tldw_chatbook.Widgets.quit_while_working import (
                refuse_quit_while_working,
            )

            return await refuse_quit_while_working(
                self,
                "Reasoning prefill is still saving. Quitting discards unsaved edits.",
            )
        if not self._has_unsaved_edits():
            return True
        from tldw_chatbook.Widgets.confirmation_dialog import (
            confirm_quit_discarding_edits,
        )

        return await confirm_quit_discarding_edits(
            self, "Your reasoning prefill edits have not been saved."
        )

    async def _perform_safe_cancel(self, *, source: str) -> None:
        if self._pending:
            self.query_one("#reasoning-status", Static).update(
                "Save is finishing. Your drafts remain here."
            )
            return
        if self._has_unsaved_edits():
            self.query_one("#reasoning-status", Static).update(
                "Unsaved changes. Keep editing or discard changes."
            )
            self.query_one("#reasoning-discard", Button).display = True
            return
        self.dismiss_safe_once(None)

    @on(Button.Pressed)
    def _button(self, event: Button.Pressed) -> None:
        action = event.button.id or ""
        if not action.startswith("reasoning-"):
            return
        event.stop()
        if self._pending:
            return
        if action == "reasoning-close":
            self.run_worker(self.request_safe_cancel(source="button"))
        elif action == "reasoning-discard":
            self.dismiss_safe_once(None)
        elif action == "reasoning-model" and self._change_model:
            self._change_model()
        elif action == "reasoning-refresh":
            # Reviews and saves publish the same editor revision. A save supersedes
            # an older review, while the pending guard above protects every save.
            self.run_worker(
                self._review(), group="reasoning-prefill-revision", exclusive=True
            )
        else:
            parts = action.split("-")
            if (
                len(parts) == 3
                and parts[1] in ("next_send", "pinned")
                and parts[2] in ("save", "clear", "reset")
            ):
                self._pending = True
                self.run_worker(
                    self._submit(parts[1], parts[2]),
                    group="reasoning-prefill-revision",
                    exclusive=True,
                )

    def set_recovery(self, recovery: bool) -> None:
        """Update controls from reviewed metadata without replacing either draft."""
        self._recovery = recovery
        self.query_one("#reasoning-pinned-save", Button).disabled = recovery
        self.query_one("#reasoning-pinned-clear", Button).disabled = recovery
        self.query_one("#reasoning-pinned-reset", Button).display = recovery

    def _owns_mounted_editor(self) -> bool:
        return self.is_mounted and self in self.app.screen_stack

    def _set_status(self, message: str) -> None:
        if self._owns_mounted_editor():
            for status in self.query("#reasoning-status").results(Static):
                status.update(message)

    def _set_summary(self, summary: str) -> None:
        if self._owns_mounted_editor():
            for label in self.query("#reasoning-summary").results(Static):
                label.update(summary)

    async def _review(self) -> None:
        if self._refresh is None:
            return
        try:
            revision, summary, baselines = await self._refresh(durable=True)
        except Exception:  # noqa: BLE001 - callback failures must not expose authored inputs
            self._set_status("Refresh unavailable. Drafts retained.")
            return
        if not self._owns_mounted_editor():
            return
        self.expected_revision = revision
        for scope, value in baselines.items():
            self._baselines[scope] = (
                (value.text, value.enabled) if value else ("", True)
            )
        self._set_summary(summary)
        self._set_status(
            "Latest state reviewed. Drafts retained; Save explicitly applies them."
        )

    async def _refresh_summary(self, revision: int) -> None:
        if self._refresh is None:
            return
        try:
            current_revision, summary, _ = await self._refresh()
        except Exception:  # noqa: BLE001 - summary failure must not change save result
            return
        if current_revision == revision:
            self._set_summary(summary)

    async def _submit(self, scope: Scope, action: str) -> None:
        submitted = self._draft(scope) if action == "save" else ("", True)
        before = self._draft(scope)
        buttons = list(self.query(Button))
        disabled = [button.disabled for button in buttons]
        for button in buttons:
            button.disabled = True
        try:
            value = make_prefill_value(*submitted) if action == "save" else None
            result = await self._apply(
                ReasoningPrefillEdit(
                    self.session_id, self.expected_revision, scope, value
                )
            )
            if not self._owns_mounted_editor():
                return
            if result.applied:
                self.expected_revision = result.revision
                self._baselines[scope] = submitted
                await self._refresh_summary(result.revision)
                if not self._owns_mounted_editor():
                    return
                if action != "save" and self._draft(scope) == before:
                    self.query_one(f"#reasoning-{scope}-text", TextArea).load_text("")
                    self.query_one(f"#reasoning-{scope}-enabled", Checkbox).value = True
                self._set_status("Section saved. Other drafts retained.")
            else:
                self._set_status(
                    "Save not applied. Drafts retained; Refresh / review before retrying."
                )
        except PrefillValidationError:
            self._set_status(
                "Use 1–4,000 characters with nonblank text and no invalid controls."
            )
        except Exception:  # noqa: BLE001 - callback failures must not expose authored inputs
            self._set_status(
                "Save failed. Drafts retained; Refresh / review before retrying."
            )
        finally:
            from tldw_chatbook.Widgets.quit_while_working import forget_quit_refusal

            self._pending = False
            forget_quit_refusal(self)
            for button, was_disabled in zip(buttons, disabled, strict=True):
                button.disabled = was_disabled
            if (
                scope == "pinned"
                and action == "reset"
                and self._owns_mounted_editor()
                and "result" in locals()
                and result.applied
            ):
                self.set_recovery(False)
