"""Inline disposable portrait review; the screen owns every external operation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from textual import on
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.message import Message
from textual.widgets import Button, Collapsible, Input, Select, Static

if TYPE_CHECKING:
    from ...Character_Chat.portrait_compositing import ComponentRole
    from ...Character_Chat.portrait_performance_authoring import (
        PortraitPerformanceDraft,
    )

FRAME_ROLE_LABELS: dict[str, str] = {
    "rest": "Rest",
    "small": "Small mouth",
    "open": "Open mouth",
    "blink_rest": "Blink rest",
    "blink_small": "Blink small",
    "blink_open": "Blink open",
}

DEFAULT_EXPRESSION_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Idle (default portrait)", "idle"),
    ("Thinking", "thinking"),
    ("Speaking", "speaking"),
    ("Error", "error"),
)
_CUSTOM_EXPRESSION_VALUE = "__custom__"


def _expression_label(key: str) -> str:
    for label, value in DEFAULT_EXPRESSION_OPTIONS:
        if value == key:
            return label
    if ":" in key:
        return key
    return key.replace("_", " ").replace("-", " ").title()


class CharacterPerformanceRequested(Message):
    """One explicit authoring action, without database or source authority."""

    def __init__(
        self,
        action: str,
        *,
        source: str = "idle",
        role: str = "rest",
        component: ComponentRole | None = None,
    ) -> None:
        super().__init__()
        self.action = action
        self.source = source
        self.role = role
        self.component = component


class PortraitPerformanceEditor(Vertical):
    """Keyboard-accessible six-pose import and review surface."""

    BUNDLED_CSS = """
    PortraitPerformanceEditor { height: $ds-height-auto; width: $ds-width-fill; }
    PortraitPerformanceEditor .portrait-review-step { height: $ds-height-auto; color: $ds-text-primary; text-style: $ds-text-strong; margin-top: $ds-space-stack; }
    PortraitPerformanceEditor .portrait-review-row { height: $ds-height-auto; width: $ds-width-fill; }
    PortraitPerformanceEditor Button.portrait-review-action { width: $ds-width-auto; margin-right: $ds-space-1; }
    PortraitPerformanceEditor .portrait-review-images { height: $ds-height-auto; width: $ds-width-fill; }
    PortraitPerformanceEditor .portrait-review-image { width: $ds-portrait-review-cols; height: $ds-portrait-review-lines; margin-right: $ds-space-2; }
    PortraitPerformanceEditor .portrait-review-copy { height: $ds-height-auto; color: $ds-text-muted; }
    PortraitPerformanceEditor.portrait-review-compact .portrait-review-row,
    PortraitPerformanceEditor.portrait-review-compact .portrait-review-images { layout: vertical; }
    """

    def __init__(self) -> None:
        super().__init__(id="portrait-performance-editor")
        self._epoch = 0
        self._draft: PortraitPerformanceDraft | None = None
        self._busy = False
        self._allowed = False
        self._saved_expressions: tuple[str, ...] = ()
        self._syncing_source = False
        self.applied = False
        self.sample_running = False
        self.compositing_available = False

    def _source_options(self) -> list[tuple[str, str]]:
        seen: set[str] = set()
        options: list[tuple[str, str]] = []
        for label, value in DEFAULT_EXPRESSION_OPTIONS:
            seen.add(value)
            options.append((label, value))
        for raw_key in self._saved_expressions:
            key = str(raw_key or "").strip()
            if not key or key in seen or key == _CUSTOM_EXPRESSION_VALUE:
                continue
            seen.add(key)
            options.append((_expression_label(key), key))
        options.append(("Custom expression key…", _CUSTOM_EXPRESSION_VALUE))
        return options

    def compose(self) -> ComposeResult:
        from ...Character_Chat.portrait_performance import FRAME_ROLES

        with Collapsible(title="Living portrait", collapsed=True):
            yield Static(
                "Six matching stills: rest, small/open mouth and their blink variants. "
                "Saved local artwork only. Save changed portrait artwork or Save reaction artwork first; text edits stay unsaved.",
                classes="portrait-review-copy",
                markup=False,
            )
            yield Static(
                "1. Expression & regions",
                classes="portrait-review-step",
                markup=False,
            )
            yield Select(
                self._source_options(),
                value="idle",
                allow_blank=False,
                id="portrait-performance-source-select",
            )
            yield Input(
                value="idle",
                placeholder="Custom expression key (e.g. happy)",
                id="portrait-performance-source",
            )
            with Horizontal(classes="portrait-review-row"):
                yield Button(
                    "Prepare saved artwork",
                    classes="portrait-review-action",
                    id="portrait-performance-prepare",
                    disabled=True,
                )
                yield Button(
                    "Edit regions…",
                    classes="portrait-review-action",
                    id="portrait-performance-regions",
                    disabled=True,
                )
            yield Static(
                "Prepare artwork to generate or import poses.",
                id="portrait-performance-status",
                markup=False,
            )
            yield Static(
                "2. Generate or import poses",
                classes="portrait-review-step",
                markup=False,
            )
            yield Static("", id="portrait-performance-slots", markup=False)
            with Horizontal(classes="portrait-review-row"):
                yield Select(
                    [
                        ("Eyelids", "eyelids"),
                        ("Small mouth", "small"),
                        ("Open mouth", "open"),
                    ],
                    value="eyelids",
                    allow_blank=False,
                    id="portrait-performance-component",
                )
                yield Button(
                    "Generate components (3)…",
                    classes="portrait-review-action",
                    id="portrait-performance-generate",
                    disabled=True,
                )
                yield Button(
                    "Retry component (1)…",
                    classes="portrait-review-action",
                    id="portrait-performance-regenerate",
                    disabled=True,
                )
            yield Static(
                "Generation sends the saved reference to your configured image-edit backend. Three requests per batch; one per selected component retry. Review destination before sending.",
                classes="portrait-review-copy",
                markup=False,
            )
            with Horizontal(classes="portrait-review-row"):
                yield Select(
                    [(FRAME_ROLE_LABELS.get(role, role), role) for role in FRAME_ROLES],
                    value="rest",
                    allow_blank=False,
                    id="portrait-performance-role",
                )
                yield Button(
                    "Import / replace…",
                    classes="portrait-review-action",
                    id="portrait-performance-import",
                    disabled=True,
                )
                yield Button(
                    "Clear slot",
                    classes="portrait-review-action",
                    id="portrait-performance-clear",
                    disabled=True,
                )
            yield Static(
                "3. Preview & speech sample",
                classes="portrait-review-step",
                markup=False,
            )
            with Horizontal(classes="portrait-review-images"):
                with Vertical(classes="portrait-review-image"):
                    yield Static("Saved source", markup=False)
                    yield Container(id="portrait-performance-source-image")
                with Vertical(classes="portrait-review-image"):
                    yield Static("Prepared poses", markup=False)
                    yield Container(id="portrait-performance-preview")
            with Horizontal(classes="portrait-review-row"):
                yield Select(
                    [
                        ("Cycle six poses", "cycle"),
                        ("Idle + blink", "idle"),
                        ("Speech sample", "speech"),
                        *[(FRAME_ROLE_LABELS.get(r, r), r) for r in FRAME_ROLES],
                    ],
                    value="cycle",
                    allow_blank=False,
                    id="portrait-performance-preview-mode",
                )
                yield Button(
                    "Play speech sample…",
                    classes="portrait-review-action",
                    id="portrait-performance-sample",
                    disabled=True,
                )
            yield Static(
                "4. Review pairs & apply",
                classes="portrait-review-step",
                markup=False,
            )
            with Horizontal(classes="portrait-review-row"):
                yield Button(
                    "Review pairs…",
                    classes="portrait-review-action",
                    id="portrait-performance-review",
                    disabled=True,
                )
                yield Button(
                    "Apply performance",
                    classes="portrait-review-action",
                    id="portrait-performance-apply",
                    disabled=True,
                )
                yield Button(
                    "Remove applied",
                    classes="portrait-review-action",
                    id="portrait-performance-remove",
                    disabled=True,
                )
                yield Button(
                    "Cancel draft",
                    classes="portrait-review-action",
                    id="portrait-performance-cancel",
                    disabled=True,
                )
            yield Static(
                "Profile-local: full profile backups include performances. Character cards, Actor Packs, sync and server exports do not.",
                classes="portrait-review-copy",
                markup=False,
            )

    def on_mount(self) -> None:
        custom_input = self.query_one("#portrait-performance-source", Input)
        custom_input.display = False
        self._sync_expressions_from_siblings()
        self.set_busy(self._busy)

    def on_resize(self) -> None:
        self.call_after_refresh(self._sync_layout)

    @on(Collapsible.Expanded)
    def _expanded(self) -> None:
        self._sync_expressions_from_siblings()
        self.call_after_refresh(self._sync_layout)

    def _sync_layout(self) -> None:
        if self.is_mounted:
            required = sum(
                child.outer_size.width for child in self.query(".portrait-review-image")
            )
            self.set_class(self.size.width < required, "portrait-review-compact")

    def _sync_expressions_from_siblings(self) -> None:
        """Pick up saved pack expression keys from any mounted sibling pack widget."""
        if not self.is_mounted:
            return
        from .personas_visual_identity_pack_widget import (
            PersonasVisualIdentityPackWidget,
        )

        ancestor = self.parent
        while ancestor is not None:
            browsers = list(ancestor.query(PersonasVisualIdentityPackWidget))
            if browsers:
                keys: list[str] = []
                for browser in browsers:
                    pack = getattr(browser, "pack", None)
                    for asset in getattr(pack, "assets", ()) or ():
                        expr_key = getattr(asset, "expression_key", None)
                        if expr_key:
                            keys.append(str(expr_key))
                self.set_saved_expressions(keys)
                return
            ancestor = ancestor.parent

    def set_saved_expressions(self, expression_keys: Iterable[str]) -> None:
        """Update the saved-expression Select options while keeping current selection."""
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in expression_keys:
            key = str(raw or "").strip()
            if key and key not in seen and key != _CUSTOM_EXPRESSION_VALUE:
                seen.add(key)
                normalized.append(key)
        next_saved = tuple(normalized)
        if next_saved == self._saved_expressions and self.is_mounted:
            return
        self._saved_expressions = next_saved
        if not self.is_mounted:
            return
        select = next(iter(self.query("#portrait-performance-source-select")), None)
        custom_input = next(iter(self.query("#portrait-performance-source")), None)
        if not isinstance(select, Select):
            return
        options = self._source_options()
        valid_values = {value for _, value in options}
        current_value = str(select.value) if select.value is not Select.NULL else "idle"
        self._syncing_source = True
        try:
            with select.prevent(Select.Changed):
                select.set_options(options)
                if current_value in valid_values:
                    select.value = current_value
                else:
                    select.value = "idle"
                    if isinstance(custom_input, Input):
                        custom_input.value = "idle"
                        custom_input.display = False
        finally:
            self._syncing_source = False

    def selected_source_expression(self) -> str:
        """Return the active expression key from the selector or custom input."""
        custom_input = next(iter(self.query("#portrait-performance-source")), None)
        select = next(iter(self.query("#portrait-performance-source-select")), None)
        input_value = (
            custom_input.value.strip() if isinstance(custom_input, Input) else ""
        )
        if isinstance(select, Select) and select.value != _CUSTOM_EXPRESSION_VALUE:
            if input_value:
                return input_value
            return str(select.value) if select.value is not Select.NULL else "idle"
        return input_value or "idle"

    @on(Select.Changed, "#portrait-performance-source-select")
    def _source_select_changed(self, event: Select.Changed) -> None:
        event.stop()
        if self._syncing_source:
            return
        custom_input = next(iter(self.query("#portrait-performance-source")), None)
        if not isinstance(custom_input, Input):
            return
        value = str(event.value)
        if value == _CUSTOM_EXPRESSION_VALUE:
            custom_input.display = True
            if custom_input.value.strip() in {"idle", "thinking", "speaking", "error"}:
                custom_input.value = ""
            custom_input.focus()
        else:
            custom_input.display = False
            custom_input.value = value

    def reset(self) -> None:
        """Invalidate pending preview work and release disposable artwork."""
        self._epoch += 1
        if self._draft is not None:
            self._draft.cancel()
        self._draft = None
        self.applied = False
        self.compositing_available = False
        if self.is_mounted:
            self.set_saved_expressions(())
            select = next(iter(self.query("#portrait-performance-source-select")), None)
            custom_input = next(iter(self.query("#portrait-performance-source")), None)
            if isinstance(select, Select):
                with select.prevent(Select.Changed):
                    select.value = "idle"
            if isinstance(custom_input, Input):
                custom_input.value = "idle"
                custom_input.display = False
            for container in self.query(
                "#portrait-performance-source-image, #portrait-performance-preview"
            ):
                container.remove_children()
            for slots in self.query("#portrait-performance-slots"):
                slots.update("")
            self.status("Draft discarded; current artwork kept.")
            self.set_busy(False)
        else:
            self._saved_expressions = ()

    def set_allowed(self, allowed: bool) -> None:
        """Expose the saved-character prerequisite; operation handlers revalidate."""
        self._allowed = allowed
        if self.is_mounted:
            if allowed:
                self._sync_expressions_from_siblings()
            self.set_busy(self._busy)

    def _disabled_tooltip(
        self, action: str, *, busy: bool, saving: bool, draft: PortraitPerformanceDraft | None
    ) -> str | None:
        if action == "cancel":
            if saving:
                return "Wait for Apply or Remove to finish before cancelling."
            if draft is None and not busy:
                return "No active Living Portrait draft to cancel."
            return None
        if action == "sample":
            if self.sample_running:
                return None
            if busy:
                return "Wait for the current portrait task to finish."
            if not self._allowed:
                return "Save this local character before playing a speech sample."
            if draft is None:
                return "Prepare saved artwork and stage all six poses to play a speech sample."
            if not draft.can_apply:
                return "Stage all six poses (generate or import) before playing a speech sample."
            return None
        if busy:
            return "Wait for the current portrait task to finish."
        if not self._allowed:
            if action == "prepare":
                return "Save this local character before preparing a Living Portrait."
            return "Save this local character to edit its Living Portrait."
        if action == "prepare":
            return None
        if draft is None:
            if action == "regions":
                return "Prepare saved artwork first to define eye and mouth regions."
            if action == "generate":
                return "Prepare saved artwork first before generating components."
            if action == "regenerate":
                return "Prepare saved artwork and generate a component batch first."
            if action == "import":
                return "Prepare saved artwork first to import pose stills."
            if action == "clear":
                return "Prepare saved artwork first to manage pose slots."
            if action == "review":
                return "Prepare saved artwork and generate a complete batch to review pairs."
            if action == "apply":
                return "Prepare saved artwork and stage all six poses before applying."
            if action == "remove":
                return "Prepare saved artwork first to inspect or remove an applied performance."
            return "Prepare saved artwork first."
        if action in {"regions", "generate"} and not self.compositing_available:
            return "Saved portrait exceeds generation image limits; import ready-made frames instead."
        if action == "regenerate" and draft.composition is None:
            return "Generate a component batch first; manual imports have no component lineage."
        if action == "review":
            if draft.composition is None:
                return "Generate a component batch to inspect paired native crops."
            if not draft.can_apply:
                return "Complete all three components before reviewing paired frames."
        if action == "apply" and not draft.can_apply:
            return "Stage all six poses (generate or import) before applying."
        if action == "remove" and not self.applied:
            return "No Living Portrait is currently applied to this expression."
        return None

    def set_busy(self, busy: bool, *, saving: bool = False) -> None:
        """Guard duplicate work while allowing non-publishing work to be discarded."""
        self._busy = busy
        draft = self._draft
        for button in self.query(Button):
            action = button.id.removeprefix("portrait-performance-")
            button.disabled = (
                busy or not self._allowed or (action != "prepare" and draft is None)
            )
            if action == "apply" and draft is not None:
                button.disabled |= not draft.can_apply
            if action == "sample":
                button.label = (
                    "Stop sample" if self.sample_running else "Play speech sample…"
                )
                button.disabled = not self.sample_running and (
                    busy or not self._allowed or draft is None or not draft.can_apply
                )
            if action in {"regions", "generate"}:
                button.disabled |= not self.compositing_available
            if action == "regenerate":
                button.disabled |= draft is None or draft.composition is None
            if action == "review":
                button.disabled |= (
                    draft is None or not draft.can_apply or draft.composition is None
                )
            if action == "remove":
                button.disabled |= not self.applied
            if action == "cancel":
                button.disabled = saving or (draft is None and not busy)
            button.tooltip = (
                self._disabled_tooltip(action, busy=busy, saving=saving, draft=draft)
                if button.disabled
                else None
            )
        for control in self.query(
            "#portrait-performance-source-select, #portrait-performance-source, "
            "#portrait-performance-role, #portrait-performance-component, "
            "#portrait-performance-preview-mode"
        ):
            control.disabled = busy or (
                control.id
                in {"portrait-performance-source-select", "portrait-performance-source"}
                and draft is not None
            )

    def status(self, text: str) -> None:
        for status in self.query("#portrait-performance-status"):
            status.update(text)

    async def show_draft(
        self,
        draft: PortraitPerformanceDraft,
        is_current: Callable[[], bool],
        *,
        motion: bool = True,
        read_speech: Callable | None = None,
    ) -> None:
        """Compare source and staged artwork with the Console's fitted renderer."""
        from ...Character_Chat.portrait_performance import (
            FRAME_ROLES,
            PortraitPerformanceRecord,
        )
        from ..Console.character_expression_avatar import CharacterExpressionAvatar

        self._draft = draft
        self._epoch += 1
        epoch = self._epoch
        self.query_one("#portrait-performance-slots", Static).update(
            "  ·  ".join(
                f"{FRAME_ROLE_LABELS.get(role, role)}: {'ready' if role in draft.staged_roles else 'missing'}"
                for role in FRAME_ROLES
            )
        )
        source = self.query_one("#portrait-performance-source-image", Container)
        preview = self.query_one("#portrait-performance-preview", Container)
        role = self.query_one("#portrait-performance-role", Select)
        preview_mode = self.query_one("#portrait-performance-preview-mode", Select)
        current = lambda: (
            self.is_mounted
            and all(
                control.is_attached for control in (source, preview, role, preview_mode)
            )
            and self._epoch == epoch
            and self._draft is draft
            and is_current()
        )
        await source.remove_children()
        await preview.remove_children()
        if not current():
            return
        # ds-runtime: Fit both images to the same measured token-sized review box.
        box = (max(1, source.parent.size.width), max(1, source.parent.size.height - 1))
        await source.mount(
            CharacterExpressionAvatar(
                draft.source_bytes,
                box=box,
                animate=False,
                is_current=current,
                monochrome=self.app.console.no_color,
                mode="pixels",
                id="portrait-performance-original",
            )
        )
        if not current():
            return
        complete = draft.can_apply
        selected = role.value
        frame = draft.frame(selected)
        if not complete and frame is None:
            self.set_busy(self._busy)
            return
        record = (
            PortraitPerformanceRecord(
                draft.source, draft.expected_revision, True, draft.frames()
            )
            if complete
            else None
        )
        mode = str(preview_mode.value)
        index = FRAME_ROLES.index(mode) if mode in FRAME_ROLES else 0
        preview_mode.tooltip = (
            None
            if motion
            else "Motion is disabled in Appearance. Select individual poses for a still preview."
        )
        avatar = CharacterExpressionAvatar(
            record.frames[index].png if complete else frame.png,
            box=box,
            animate=complete and motion,
            is_current=current,
            monochrome=self.app.console.no_color,
            mode="pixels",
            id="portrait-performance-staged",
            performance=record if motion else None,
            read_speech=read_speech,
        )
        avatar.set_preview_mode(str(preview_mode.value))
        await preview.mount(avatar)
        if current():
            self.set_busy(self._busy)

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        if not event.button.id or not event.button.id.startswith(
            "portrait-performance-"
        ):
            return
        event.stop()
        self.post_message(
            CharacterPerformanceRequested(
                event.button.id.removeprefix("portrait-performance-"),
                source=self.selected_source_expression(),
                role=str(self.query_one("#portrait-performance-role", Select).value),
                component=str(
                    self.query_one("#portrait-performance-component", Select).value
                )
                if event.button.id == "portrait-performance-regenerate"
                else None,
            )
        )

    @on(Select.Changed, "#portrait-performance-preview-mode")
    def _preview_mode(self, event: Select.Changed) -> None:
        event.stop()
        if self._draft is not None:
            self.post_message(CharacterPerformanceRequested("preview"))

    @on(Select.Changed, "#portrait-performance-role")
    def _role_changed(self, event: Select.Changed) -> None:
        event.stop()
        if self._draft is not None:
            self.post_message(CharacterPerformanceRequested("preview"))
