"""SafeModalDismissMixin modals for Writing background helper dispatch and review."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Static

from tldw_chatbook.UI.Writing_Modules.writing_helper_models import (
    HELPER_KIND_LABELS,
    RESEARCH_SOURCE_KEYS,
    ResearchSourceKey,
    WritingHelperKind,
    format_helper_preview_markdown,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

_DISPATCH_HEADINGS: dict[str, str] = {
    "research": "Research Topic",
    "character": "Draft Character",
    "world_info": "Draft World-Info / Lore",
    "custom": "Custom Background Task",
}

_DISPATCH_PLACEHOLDERS: dict[str, str] = {
    "research": "Topic, question, or detail to research…",
    "character": "Character concept, role, or traits…",
    "world_info": "Location, item, faction, or lore concept…",
    "custom": "Instruction for the background task…",
}

_SOURCE_CHECKBOX_IDS: tuple[tuple[ResearchSourceKey, str], ...] = (
    ("project", "#writing-helper-src-project"),
    ("library", "#writing-helper-src-library"),
    ("web", "#writing-helper-src-web"),
)

_REVIEW_BUTTON_ACTIONS: dict[
    str, Literal["copy", "retry", "cancel", "mark_done", "discard", "delete"]
] = {
    "writing-helper-review-copy": "copy",
    "writing-helper-review-retry": "retry",
    "writing-helper-review-cancel": "cancel",
    "writing-helper-review-mark-done": "mark_done",
    "writing-helper-review-discard": "discard",
    "writing-helper-review-delete": "delete",
}


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _extract_draft_name(job: Mapping[str, Any]) -> str:
    payload = job.get("result_payload")
    if isinstance(payload, Mapping):
        draft = payload.get("draft")
        if isinstance(draft, Mapping):
            return str(draft.get("name") or "").strip()
    return ""


@dataclass(frozen=True)
class HelperDispatchResult:
    """Validated prompt and source selection returned by ``WritingHelperDispatchModal``."""

    prompt: str
    sources: tuple[ResearchSourceKey, ...] = ()


@dataclass(frozen=True)
class HelperReviewAction:
    """User action returned by ``WritingHelperReviewModal``."""

    action: Literal[
        "save", "copy", "retry", "cancel", "mark_done", "discard", "delete"
    ]
    override_name: str | None = None


class WritingHelperDispatchModal(
    SafeModalDismissMixin, ModalScreen[HelperDispatchResult | None]
):
    """Quiet single-line dispatch modal for background writing helpers."""

    SAFE_MODAL_CONTENT = "#writing-helper-dispatch-dialog"
    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    def __init__(
        self,
        *,
        kind: WritingHelperKind,
        provider_label: str,
        block_reason: str | None = None,
        initial_prompt: str = "",
        has_active_scene: bool = True,
        initial_sources: tuple[ResearchSourceKey, ...] = RESEARCH_SOURCE_KEYS,
        show_egress_notice: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.add_class("writing-modal")
        self._kind: WritingHelperKind = kind
        self._provider_label = str(provider_label or "").strip() or "Unconfigured"
        self._block_reason = _clean_optional_text(block_reason)
        self._initial_prompt = str(initial_prompt or "")[:500].strip()
        self._has_active_scene = bool(has_active_scene)
        self._initial_sources: tuple[ResearchSourceKey, ...] = tuple(initial_sources)
        self._show_egress_notice = bool(show_egress_notice)

    def compose(self) -> ComposeResult:
        heading = _DISPATCH_HEADINGS.get(self._kind, "Background Helper")
        placeholder = _DISPATCH_PLACEHOLDERS.get(
            self._kind, "Enter topic or instruction…"
        )
        with Vertical(
            id="writing-helper-dispatch-dialog", classes="writing-modal-dialog"
        ):
            yield Static(
                heading,
                id="writing-helper-dispatch-heading",
                classes="writing-modal-heading",
                markup=False,
            )
            yield Static(
                f"Provider: {self._provider_label}",
                id="writing-helper-provider",
                markup=False,
            )
            yield Static(
                self._block_reason or "",
                id="writing-helper-block-notice",
                markup=False,
            )
            yield Input(
                value=self._initial_prompt,
                placeholder=placeholder,
                id="writing-helper-prompt",
            )
            if self._kind == "research":
                with Horizontal(id="writing-helper-sources"):
                    yield Checkbox(
                        "Project",
                        value=(
                            "project" in self._initial_sources
                            and self._has_active_scene
                        ),
                        disabled=not self._has_active_scene,
                        id="writing-helper-src-project",
                    )
                    yield Checkbox(
                        "Library",
                        value=("library" in self._initial_sources),
                        id="writing-helper-src-library",
                    )
                    yield Checkbox(
                        "Web",
                        value=("web" in self._initial_sources),
                        id="writing-helper-src-web",
                    )
                if self._show_egress_notice:
                    yield Static(
                        f"Selected sources will be sent to {self._provider_label}",
                        id="writing-helper-egress-notice",
                        markup=False,
                    )
            yield Static("", id="writing-helper-error", markup=False)
            with Horizontal(
                id="writing-helper-dispatch-actions",
                classes="writing-modal-actions",
            ):
                yield Button("Cancel", id="writing-helper-cancel")
                yield Button(
                    "Dispatch",
                    id="writing-helper-submit",
                    variant="primary",
                    disabled=bool(self._block_reason),
                )

    def on_mount(self) -> None:
        try:
            self.query_one("#writing-helper-block-notice", Static).display = bool(
                self._block_reason
            )
            self.query_one("#writing-helper-error", Static).display = False
            self.query_one("#writing-helper-prompt", Input).focus()
        except NoMatches:
            pass

    def _collect_sources(self) -> tuple[ResearchSourceKey, ...]:
        if self._kind != "research":
            return ()
        selected: list[ResearchSourceKey] = []
        for source_key, selector in _SOURCE_CHECKBOX_IDS:
            try:
                checkbox = self.query_one(selector, Checkbox)
            except NoMatches:
                continue
            if checkbox.value and not checkbox.disabled:
                selected.append(source_key)
        return tuple(selected)

    def _show_error(self, message: str) -> None:
        try:
            err = self.query_one("#writing-helper-error", Static)
            err.update(Text(message))
            err.display = bool(message)
        except NoMatches:
            pass

    def _submit(self) -> None:
        if self._block_reason:
            return
        try:
            prompt_input = self.query_one("#writing-helper-prompt", Input)
        except NoMatches:
            return
        prompt = prompt_input.value.strip()
        if not prompt:
            self._show_error("Enter a topic or instruction.")
            prompt_input.focus()
            return
        self._show_error("")
        self.dismiss_safe_once(
            HelperDispatchResult(prompt=prompt, sources=self._collect_sources())
        )

    @on(Input.Submitted, "#writing-helper-prompt")
    def _handle_prompt_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._submit()

    @on(Button.Pressed, "#writing-helper-submit")
    def _handle_submit_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._submit()

    @on(Button.Pressed, "#writing-helper-cancel")
    async def _handle_cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


class WritingHelperReviewModal(
    SafeModalDismissMixin, ModalScreen[HelperReviewAction | None]
):
    """Full-content review modal for completed or in-flight writing helper jobs."""

    SAFE_MODAL_CONTENT = "#writing-helper-review-dialog"
    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Close", show=False),
    ]

    def __init__(
        self,
        *,
        job: Mapping[str, Any],
        target_label: str,
        duplicate_name_warning: str | None = None,
        save_disabled_reason: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.add_class("writing-modal")
        self._job: dict[str, Any] = dict(job or {})
        self._kind = str(self._job.get("kind") or "custom").strip().lower()
        self._status = str(self._job.get("status") or "queued").strip().lower()
        self._target_label = str(target_label or "").strip() or "Project"
        self._duplicate_name_warning = _clean_optional_text(duplicate_name_warning)
        self._save_disabled_reason = _clean_optional_text(save_disabled_reason)
        self._draft_name = _extract_draft_name(self._job)
        self._show_rename = bool(
            self._duplicate_name_warning
            and self._status == "ready"
            and self._kind in {"character", "world_info"}
        )
        self._show_save_hint = bool(
            self._save_disabled_reason and self._status == "ready"
        )

    def _compose_action_buttons(self, *, has_scene: bool) -> ComposeResult:
        if self._status == "ready":
            if self._kind in {"character", "world_info"}:
                save_label = "Save & Link" if has_scene else "Save"
                yield Button(
                    save_label,
                    id="writing-helper-review-save",
                    variant="primary",
                    disabled=bool(self._save_disabled_reason),
                )
                yield Button("Copy", id="writing-helper-review-copy")
                yield Button("Discard", id="writing-helper-review-discard")
            elif self._kind == "research":
                yield Button(
                    "Save Citations",
                    id="writing-helper-review-save",
                    variant="primary",
                    disabled=bool(self._save_disabled_reason),
                )
                yield Button("Copy Brief", id="writing-helper-review-copy")
                yield Button("Discard", id="writing-helper-review-discard")
            else:
                yield Button(
                    "Mark Done",
                    id="writing-helper-review-mark-done",
                    variant="primary",
                )
                yield Button("Copy", id="writing-helper-review-copy")
                yield Button("Discard", id="writing-helper-review-discard")
        elif self._status in {"queued", "running"}:
            yield Button(
                "Cancel Job",
                id="writing-helper-review-cancel",
                variant="warning",
            )
        elif self._status in {"failed", "interrupted", "cancelled"}:
            yield Button(
                "Retry",
                id="writing-helper-review-retry",
                variant="primary",
            )
            yield Button("Discard", id="writing-helper-review-discard")
        elif self._status == "saved":
            yield Button(
                "Saved ✓",
                id="writing-helper-review-saved",
                disabled=True,
            )
            yield Button("Copy", id="writing-helper-review-copy")
            yield Button("Delete", id="writing-helper-review-delete")

        yield Button("Close", id="writing-helper-review-close")

    def compose(self) -> ComposeResult:
        kind_label = HELPER_KIND_LABELS.get(
            self._kind, self._kind.replace("_", " ").title()
        )
        title = str(
            self._job.get("title") or self._job.get("prompt") or "Helper Job"
        ).strip()
        provider = str(self._job.get("provider_label") or "unknown").strip()
        has_scene = bool(str(self._job.get("origin_scene_id") or "").strip())

        with Vertical(
            id="writing-helper-review-dialog", classes="writing-modal-dialog"
        ):
            yield Static(
                f"[{kind_label}] {title}",
                id="writing-helper-review-heading",
                classes="writing-modal-heading",
                markup=False,
            )
            yield Static(
                f"{self._status.title()} · {provider} · Target: {self._target_label}",
                id="writing-helper-review-meta",
                markup=False,
            )
            if self._show_rename:
                yield Static(
                    self._duplicate_name_warning or "",
                    id="writing-helper-duplicate-warning",
                    markup=False,
                )
                yield Input(
                    value=self._draft_name,
                    placeholder="Optional new name before saving",
                    id="writing-helper-rename-input",
                )
            if self._show_save_hint:
                yield Static(
                    self._save_disabled_reason or "",
                    id="writing-helper-save-hint",
                    markup=False,
                )
            with VerticalScroll(id="writing-helper-review-scroll", can_focus=True):
                yield Static(
                    format_helper_preview_markdown(
                        self._job, duplicate_name_warning=self._duplicate_name_warning
                    ),
                    id="writing-helper-review-body",
                    markup=False,
                )
            with Horizontal(
                id="writing-helper-review-actions",
                classes="writing-modal-actions",
            ):
                yield from self._compose_action_buttons(has_scene=has_scene)

    def on_mount(self) -> None:
        try:
            self.query_one("#writing-helper-review-scroll", VerticalScroll).focus()
        except NoMatches:
            pass

    def _submit_save(self) -> None:
        if self._save_disabled_reason or self._status != "ready":
            return
        override_name: str | None = None
        if self._show_rename:
            try:
                raw_name = self.query_one(
                    "#writing-helper-rename-input", Input
                ).value.strip()
            except NoMatches:
                raw_name = ""
            if raw_name and raw_name != self._draft_name:
                override_name = raw_name
        self.dismiss_safe_once(
            HelperReviewAction(action="save", override_name=override_name)
        )

    @on(Input.Submitted, "#writing-helper-rename-input")
    def _handle_rename_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._submit_save()

    @on(Button.Pressed, "#writing-helper-review-save")
    def _handle_save_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._submit_save()

    @on(Button.Pressed, "#writing-helper-review-close")
    async def _handle_close_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    @on(Button.Pressed)
    def _handle_action_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        action = _REVIEW_BUTTON_ACTIONS.get(button_id)
        if action is None:
            return
        event.stop()
        self.dismiss_safe_once(HelperReviewAction(action=action))


__all__ = [
    "HelperDispatchResult",
    "HelperReviewAction",
    "WritingHelperDispatchModal",
    "WritingHelperReviewModal",
]
